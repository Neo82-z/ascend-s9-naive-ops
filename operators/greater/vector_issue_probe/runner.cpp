#include "acl/acl.h"

#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

constexpr uint32_t kRowCount = 8;
constexpr uint32_t kRowLength = 128;
constexpr uint32_t kTotalLength = kRowCount * kRowLength;

// Exact IEEE-754 half encodings for the integers -4 through 4.  Restricting
// the probe to exactly representable finite values keeps the host oracle
// independent of any host-side half conversion library.
constexpr uint16_t kHalfBits[] = {
    0xc400, 0xc200, 0xc000, 0xbc00, 0x0000,
    0x3c00, 0x4000, 0x4200, 0x4400,
};

void CheckAcl(aclError status, const char *expression)
{
    if (status != ACL_SUCCESS) {
        throw std::runtime_error(
            std::string(expression) + " failed with ACL error " +
            std::to_string(status));
    }
}

#define CHECK_ACL(expression) CheckAcl((expression), #expression)

uint32_t ParseCount(const char *text, const char *name)
{
    char *end = nullptr;
    const unsigned long value = std::strtoul(text, &end, 10);
    if (end == text || *end != '\0' || value > UINT32_MAX) {
        throw std::invalid_argument(
            std::string("invalid ") + name + ": " + text);
    }
    return static_cast<uint32_t>(value);
}

int32_t DeviceId()
{
    const char *value = std::getenv("ASCEND_DEVICE_ID");
    return value == nullptr ? 0 : static_cast<int32_t>(ParseCount(value, "device"));
}

std::string KernelName(const std::string &variant)
{
    if (variant != "row_loop" && variant != "repeat_stride" &&
        variant != "flat_count") {
        throw std::invalid_argument("unknown variant: " + variant);
    }
    return "greater_vector_issue_" + variant;
}

}  // namespace

int main(int argc, char **argv)
{
    if (argc < 3 || argc > 5) {
        std::cerr << "usage: " << argv[0]
                  << " VARIANT FATBIN [WARMUP] [ITERATIONS]\n";
        return 2;
    }

    try {
        const std::string variant = argv[1];
        const std::string kernelName = KernelName(variant);
        const char *fatbin = argv[2];
        const uint32_t warmup = argc >= 4 ? ParseCount(argv[3], "warmup") : 0;
        const uint32_t iterations =
            argc >= 5 ? ParseCount(argv[4], "iterations") : 1;
        if (iterations == 0) {
            throw std::invalid_argument("iterations must be positive");
        }

        std::vector<uint16_t> reused(kRowLength);
        std::vector<uint16_t> changing(kTotalLength);
        std::vector<uint8_t> expected(kTotalLength);
        std::vector<uint8_t> actual(kTotalLength, 0xff);

        for (uint32_t column = 0; column < kRowLength; ++column) {
            const int32_t reusedLevel =
                static_cast<int32_t>((column * 5 + 3) % 9) - 4;
            reused[column] = kHalfBits[reusedLevel + 4];
            for (uint32_t row = 0; row < kRowCount; ++row) {
                const uint32_t offset = row * kRowLength + column;
                const int32_t changingLevel =
                    static_cast<int32_t>((row * 7 + column * 2 + 1) % 9) - 4;
                changing[offset] = kHalfBits[changingLevel + 4];
                expected[offset] = reusedLevel > changingLevel ? 1 : 0;
            }
        }

        CHECK_ACL(aclInit(nullptr));
        const int32_t deviceId = DeviceId();
        CHECK_ACL(aclrtSetDevice(deviceId));
        aclrtStream stream = nullptr;
        CHECK_ACL(aclrtCreateStream(&stream));

        void *reusedDevice = nullptr;
        void *changingDevice = nullptr;
        void *outputDevice = nullptr;
        const size_t reusedBytes = reused.size() * sizeof(uint16_t);
        const size_t changingBytes = changing.size() * sizeof(uint16_t);
        const size_t outputBytes = actual.size() * sizeof(uint8_t);
        void *reusedHost = nullptr;
        void *changingHost = nullptr;
        void *outputHost = nullptr;
        CHECK_ACL(aclrtMallocHost(&reusedHost, reusedBytes));
        CHECK_ACL(aclrtMallocHost(&changingHost, changingBytes));
        CHECK_ACL(aclrtMallocHost(&outputHost, outputBytes));
        std::memcpy(reusedHost, reused.data(), reusedBytes);
        std::memcpy(changingHost, changing.data(), changingBytes);
        CHECK_ACL(aclrtMalloc(
            &reusedDevice, reusedBytes, ACL_MEM_MALLOC_HUGE_FIRST));
        CHECK_ACL(aclrtMalloc(
            &changingDevice, changingBytes, ACL_MEM_MALLOC_HUGE_FIRST));
        CHECK_ACL(aclrtMalloc(
            &outputDevice, outputBytes, ACL_MEM_MALLOC_HUGE_FIRST));
        CHECK_ACL(aclrtMemcpy(
            reusedDevice, reusedBytes, reusedHost, reusedBytes,
            ACL_MEMCPY_HOST_TO_DEVICE));
        CHECK_ACL(aclrtMemcpy(
            changingDevice, changingBytes, changingHost, changingBytes,
            ACL_MEMCPY_HOST_TO_DEVICE));

        aclrtBinHandle binary = nullptr;
        aclrtFuncHandle function = nullptr;
        aclrtArgsHandle arguments = nullptr;
        aclrtParamHandle parameter = nullptr;
        CHECK_ACL(aclrtBinaryLoadFromFile(fatbin, nullptr, &binary));
        CHECK_ACL(aclrtBinaryGetFunction(
            binary, kernelName.c_str(), &function));
        CHECK_ACL(aclrtKernelArgsInit(function, &arguments));
        CHECK_ACL(aclrtKernelArgsAppend(
            arguments, &reusedDevice, sizeof(uintptr_t), &parameter));
        CHECK_ACL(aclrtKernelArgsAppend(
            arguments, &changingDevice, sizeof(uintptr_t), &parameter));
        CHECK_ACL(aclrtKernelArgsAppend(
            arguments, &outputDevice, sizeof(uintptr_t), &parameter));
        CHECK_ACL(aclrtKernelArgsFinalize(arguments));

        auto launch = [&]() {
            CHECK_ACL(aclrtLaunchKernelWithConfig(
                function, 1, stream, nullptr, arguments, nullptr));
        };
        for (uint32_t index = 0; index < warmup; ++index) {
            launch();
        }
        CHECK_ACL(aclrtSynchronizeStream(stream));

        const auto begin = std::chrono::steady_clock::now();
        for (uint32_t index = 0; index < iterations; ++index) {
            launch();
        }
        CHECK_ACL(aclrtSynchronizeStream(stream));
        const auto end = std::chrono::steady_clock::now();

        CHECK_ACL(aclrtMemcpy(
            outputHost, outputBytes, outputDevice, outputBytes,
            ACL_MEMCPY_DEVICE_TO_HOST));
        std::memcpy(actual.data(), outputHost, outputBytes);
        size_t mismatchCount = 0;
        size_t firstMismatch = 0;
        for (size_t index = 0; index < actual.size(); ++index) {
            if (actual[index] != expected[index]) {
                if (mismatchCount == 0) {
                    firstMismatch = index;
                }
                ++mismatchCount;
            }
        }

        const double elapsedUs =
            std::chrono::duration<double, std::micro>(end - begin).count();
        std::cout << "variant=" << variant
                  << " kernel=" << kernelName
                  << " warmup=" << warmup
                  << " iterations=" << iterations
                  << " batched_wall_mean_us=" << elapsedUs / iterations
                  << " mismatches=" << mismatchCount;
        if (mismatchCount != 0) {
            std::cout << " first_mismatch=" << firstMismatch
                      << " expected=" << static_cast<uint32_t>(expected[firstMismatch])
                      << " actual=" << static_cast<uint32_t>(actual[firstMismatch]);
        }
        std::cout << '\n';

        CHECK_ACL(aclrtBinaryUnLoad(binary));
        CHECK_ACL(aclrtFree(reusedDevice));
        CHECK_ACL(aclrtFree(changingDevice));
        CHECK_ACL(aclrtFree(outputDevice));
        CHECK_ACL(aclrtFreeHost(reusedHost));
        CHECK_ACL(aclrtFreeHost(changingHost));
        CHECK_ACL(aclrtFreeHost(outputHost));
        CHECK_ACL(aclrtDestroyStream(stream));
        CHECK_ACL(aclrtResetDevice(deviceId));
        CHECK_ACL(aclFinalize());
        return mismatchCount == 0 ? 0 : 1;
    } catch (const std::exception &error) {
        std::cerr << "vector issue probe failed: " << error.what() << '\n';
        return 1;
    }
}
