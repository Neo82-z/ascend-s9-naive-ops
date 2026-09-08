#include "acl/acl.h"

#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {

constexpr uint32_t kRowCount = 8;
constexpr uint32_t kRowLength = 128;
constexpr uint32_t kTotalLength = kRowCount * kRowLength;
constexpr uint32_t kInt32RowCount = 30;
constexpr uint32_t kInt32RowLength = 128;
constexpr uint32_t kInt32TotalLength =
    kInt32RowCount * kInt32RowLength;
constexpr uint32_t kCompactInt32RowLength = 100;
constexpr uint32_t kCompactInt32TotalLength =
    kInt32RowCount * kCompactInt32RowLength;
constexpr uint32_t kGatherRepeatElements = 64;
constexpr uint32_t kGatherPhaseCount = 25;
constexpr uint32_t kGatherPhaseOffsetCount =
    kGatherRepeatElements * kGatherPhaseCount;
constexpr uint32_t kWindowDomainCount = 32;
constexpr uint32_t kWindowPeriodsPerDomain = 64;
constexpr uint32_t kWindowRowLength = 100;
constexpr uint32_t kDenseTransportBlockCount = 48;
constexpr uint32_t kDenseTransportElements = 6072000;
constexpr uint32_t kKey10RooflineElements = 39321600;
constexpr uint32_t kCompactTransportPeriodCount = 2024;
constexpr uint32_t kCompactTransportRowLength = 300;
constexpr uint32_t kCompactTransportPeriodRows = 30;
constexpr uint32_t kWindowPeriodRows = 30;
constexpr uint32_t kWindowPeriodLength = kWindowRowLength * kWindowPeriodRows;

// Exact IEEE-754 half encodings for the integers -4 through 4.  Restricting
// the probe to exactly representable finite values keeps the host oracle
// independent of any host-side half conversion library.
constexpr uint16_t kHalfBits[] = {
    0xc400, 0xc200, 0xc000, 0xbc00, 0x0000,
    0x3c00, 0x4000, 0x4200, 0x4400,
};

constexpr int32_t kInt32Values[] = {
    INT32_MIN,
    INT32_MIN + 1,
    -1000000007,
    -65537,
    -1,
    0,
    1,
    65537,
    1000000007,
    INT32_MAX - 1,
    INT32_MAX,
};

struct ProbeData {
    std::vector<uint8_t> reused;
    std::vector<uint8_t> changing;
    std::vector<uint8_t> expected;
};

template <typename T>
std::vector<uint8_t> ToBytes(const std::vector<T> &values)
{
    std::vector<uint8_t> bytes(values.size() * sizeof(T));
    std::memcpy(bytes.data(), values.data(), bytes.size());
    return bytes;
}

ProbeData BuildFp16Data()
{
    std::vector<uint16_t> reused(kRowLength);
    std::vector<uint16_t> changing(kTotalLength);
    std::vector<uint8_t> expected(kTotalLength);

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
    return {ToBytes(reused), ToBytes(changing), std::move(expected)};
}

ProbeData BuildInt32Data()
{
    constexpr uint32_t valueCount =
        sizeof(kInt32Values) / sizeof(kInt32Values[0]);
    std::vector<int32_t> reused(kInt32RowLength);
    std::vector<int32_t> changing(kInt32TotalLength);
    std::vector<uint8_t> expected(kInt32TotalLength);

    for (uint32_t column = 0; column < kInt32RowLength; ++column) {
        const int32_t reusedValue =
            kInt32Values[(column * 5 + 3) % valueCount];
        reused[column] = reusedValue;
        for (uint32_t row = 0; row < kInt32RowCount; ++row) {
            const uint32_t offset = row * kInt32RowLength + column;
            const int32_t changingValue =
                kInt32Values[(row * 7 + column * 2 + 1) % valueCount];
            changing[offset] = changingValue;
            expected[offset] = reusedValue > changingValue ? 1 : 0;
        }
    }
    return {ToBytes(reused), ToBytes(changing), std::move(expected)};
}

ProbeData BuildCompactInt32Data()
{
    constexpr uint32_t valueCount =
        sizeof(kInt32Values) / sizeof(kInt32Values[0]);
    std::vector<int32_t> reused(kCompactInt32RowLength);
    std::vector<int32_t> changing(kCompactInt32TotalLength);
    std::vector<uint8_t> expected(kCompactInt32TotalLength);

    for (uint32_t column = 0; column < kCompactInt32RowLength; ++column) {
        const int32_t reusedValue =
            kInt32Values[(column * 5 + 3) % valueCount];
        reused[column] = reusedValue;
        for (uint32_t row = 0; row < kInt32RowCount; ++row) {
            const uint32_t offset =
                row * kCompactInt32RowLength + column;
            const int32_t changingValue =
                kInt32Values[(row * 7 + column * 2 + 1) % valueCount];
            changing[offset] = changingValue;
            expected[offset] = reusedValue > changingValue ? 1 : 0;
        }
    }
    return {ToBytes(reused), ToBytes(changing), std::move(expected)};
}

ProbeData BuildWindowData()
{
    std::vector<int32_t> reused(kWindowDomainCount * kWindowRowLength);
    std::vector<int32_t> changing(
        kWindowPeriodsPerDomain * kWindowPeriodLength);
    std::vector<uint8_t> expected(kWindowDomainCount, 0xff);
    for (size_t index = 0; index < reused.size(); ++index) {
        reused[index] = static_cast<int32_t>(index * 17 + 3);
    }
    for (size_t index = 0; index < changing.size(); ++index) {
        changing[index] = static_cast<int32_t>(index * 29 + 5);
    }
    return {ToBytes(reused), ToBytes(changing), std::move(expected)};
}

ProbeData BuildDenseData(bool semantic)
{
    std::vector<float> self(kDenseTransportElements);
    std::vector<float> other(kDenseTransportElements);
    std::vector<uint8_t> output(kDenseTransportElements);
    for (uint32_t index = 0; index < kDenseTransportElements; ++index) {
        self[index] = static_cast<float>(
            static_cast<int32_t>(index % 257U) - 128);
        other[index] = static_cast<float>(
            static_cast<int32_t>((index * 7U + 3U) % 257U) - 128);
        output[index] = semantic
            ? static_cast<uint8_t>(self[index] > other[index])
            : 0xff;
    }
    return {ToBytes(self), ToBytes(other), std::move(output)};
}

ProbeData BuildCompactTransportData()
{
    const size_t reusedBytes =
        static_cast<size_t>(kCompactTransportPeriodCount) *
        kCompactTransportRowLength * sizeof(int32_t);
    const size_t changingBytes = reusedBytes *
        kCompactTransportPeriodRows;
    return {
        std::vector<uint8_t>(reusedBytes, 0),
        std::vector<uint8_t>(changingBytes, 0),
        std::vector<uint8_t>(1, 0xff),
    };
}

ProbeData BuildKey10RooflineData()
{
    return {
        std::vector<uint8_t>(32, 0),
        std::vector<uint8_t>(
            static_cast<size_t>(kKey10RooflineElements) * sizeof(int32_t),
            0x5a),
        std::vector<uint8_t>(kKey10RooflineElements, 0xff),
    };
}

bool IsCompactTransportVariant(const std::string &variant)
{
    return variant == "compact_run300_mte2_roofline";
}

bool IsDenseVariant(const std::string &variant)
{
    return variant == "dense_transport_full" ||
        variant == "dense_fp32_count" ||
        variant == "dense_fp32_repeat";
}

bool IsDenseTransportVariant(const std::string &variant)
{
    return variant == "dense_transport_full";
}

bool IsKey10RooflineVariant(const std::string &variant)
{
    return variant == "key10_rect_mte2" ||
        variant == "key10_contig_mte2" ||
        variant == "key10_rect_mte3" ||
        variant == "key10_contig_mte3" ||
        variant == "key10_rect_duplex" ||
        variant == "key10_contig_duplex" ||
        variant == "key10_rect_duplex_independent" ||
        variant == "key10_contig_duplex_independent" ||
        variant == "key10_rect_duplex_input_bypass" ||
        variant == "key10_rect_duplex_output_bypass" ||
        variant == "key10_rect_duplex_both_bypass";
}

bool IsWindowVariant(const std::string &variant)
{
    return variant.rfind("window_", 0) == 0;
}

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
        variant != "flat_count" && variant != "int32_row_loop" &&
        variant != "int32_flat_materialized" &&
        variant != "int32_ub_broadcast_flat" &&
        variant != "int32_row_padded_batch" &&
        variant != "int32_compact_batch" &&
        variant != "int32_gather_compact_batch" &&
        variant != "int32_gather_reciprocal_compact_batch" &&
        variant != "int32_gather_lut_compact_batch" &&
        variant != "compact_run300_mte2_roofline" &&
        variant != "dense_transport_full" &&
        variant != "dense_fp32_count" &&
        variant != "dense_fp32_repeat" &&
        !IsKey10RooflineVariant(variant) &&
        variant != "window_quotient40" &&
        variant != "window_bidirectional40" &&
        variant != "window_round_robin40" &&
        variant != "window_domain_same" &&
        variant != "window_stagger1" &&
        variant != "window_colour2") {
        throw std::invalid_argument("unknown variant: " + variant);
    }
    return "greater_vector_issue_" + variant;
}

ProbeData BuildProbeData(const std::string &variant)
{
    if (IsCompactTransportVariant(variant)) {
        return BuildCompactTransportData();
    }
    if (IsDenseVariant(variant)) {
        return BuildDenseData(!IsDenseTransportVariant(variant));
    }
    if (IsKey10RooflineVariant(variant)) {
        return BuildKey10RooflineData();
    }
    if (IsWindowVariant(variant)) {
        return BuildWindowData();
    }
    if (variant == "int32_row_padded_batch" ||
        variant == "int32_compact_batch" ||
        variant == "int32_gather_compact_batch" ||
        variant == "int32_gather_reciprocal_compact_batch" ||
        variant == "int32_gather_lut_compact_batch") {
        return BuildCompactInt32Data();
    }
    return variant.rfind("int32_", 0) == 0
        ? BuildInt32Data()
        : BuildFp16Data();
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

        ProbeData data = BuildProbeData(variant);
        std::vector<uint8_t> actual(data.expected.size(), 0xff);

        CHECK_ACL(aclInit(nullptr));
        const int32_t deviceId = DeviceId();
        CHECK_ACL(aclrtSetDevice(deviceId));
        aclrtStream stream = nullptr;
        CHECK_ACL(aclrtCreateStream(&stream));

        void *reusedDevice = nullptr;
        void *changingDevice = nullptr;
        void *outputDevice = nullptr;
        void *gatherOffsetDevice = nullptr;
        const size_t reusedBytes = data.reused.size();
        const size_t changingBytes = data.changing.size();
        const size_t outputBytes = actual.size() * sizeof(uint8_t);
        void *reusedHost = nullptr;
        void *changingHost = nullptr;
        void *outputHost = nullptr;
        CHECK_ACL(aclrtMallocHost(&reusedHost, reusedBytes));
        CHECK_ACL(aclrtMallocHost(&changingHost, changingBytes));
        CHECK_ACL(aclrtMallocHost(&outputHost, outputBytes));
        std::memcpy(reusedHost, data.reused.data(), reusedBytes);
        std::memcpy(changingHost, data.changing.data(), changingBytes);
        CHECK_ACL(aclrtMalloc(
            &reusedDevice, reusedBytes, ACL_MEM_MALLOC_HUGE_FIRST));
        CHECK_ACL(aclrtMalloc(
            &changingDevice, changingBytes, ACL_MEM_MALLOC_HUGE_FIRST));
        CHECK_ACL(aclrtMalloc(
            &outputDevice, outputBytes, ACL_MEM_MALLOC_HUGE_FIRST));
        std::vector<uint32_t> gatherOffsets;
        if (variant == "int32_gather_lut_compact_batch") {
            gatherOffsets.resize(kGatherPhaseOffsetCount);
            for (uint32_t index = 0;
                 index < kGatherPhaseOffsetCount;
                 ++index) {
                gatherOffsets[index] =
                    index % kCompactInt32RowLength * sizeof(int32_t);
            }
            const size_t gatherOffsetBytes =
                gatherOffsets.size() * sizeof(uint32_t);
            CHECK_ACL(aclrtMalloc(
                &gatherOffsetDevice,
                gatherOffsetBytes,
                ACL_MEM_MALLOC_HUGE_FIRST));
            CHECK_ACL(aclrtMemcpy(
                gatherOffsetDevice,
                gatherOffsetBytes,
                gatherOffsets.data(),
                gatherOffsetBytes,
                ACL_MEMCPY_HOST_TO_DEVICE));
        }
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
        if (variant == "int32_gather_lut_compact_batch") {
            CHECK_ACL(aclrtKernelArgsAppend(
                arguments,
                &gatherOffsetDevice,
                sizeof(uintptr_t),
                &parameter));
        }
        CHECK_ACL(aclrtKernelArgsFinalize(arguments));

        auto launch = [&]() {
            uint32_t blockDim = 1;
            if (variant == "window_quotient40" ||
                variant == "window_bidirectional40" ||
                variant == "window_round_robin40") {
                blockDim = 40;
            } else if (IsWindowVariant(variant)) {
                blockDim = kWindowDomainCount;
            } else if (IsDenseVariant(variant) ||
                       IsKey10RooflineVariant(variant) ||
                       IsCompactTransportVariant(variant)) {
                blockDim = IsKey10RooflineVariant(variant)
                    ? 40
                    : kDenseTransportBlockCount;
            }
            CHECK_ACL(aclrtLaunchKernelWithConfig(
                function, blockDim, stream, nullptr, arguments, nullptr));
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
        for (size_t index = 0;
             !IsWindowVariant(variant) &&
                 !IsDenseTransportVariant(variant) &&
                 !IsKey10RooflineVariant(variant) &&
                 !IsCompactTransportVariant(variant) &&
                 index < actual.size(); ++index) {
            if (actual[index] != data.expected[index]) {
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
                      << " expected="
                      << static_cast<uint32_t>(data.expected[firstMismatch])
                      << " actual=" << static_cast<uint32_t>(actual[firstMismatch]);
        }
        std::cout << '\n';

        CHECK_ACL(aclrtBinaryUnLoad(binary));
        CHECK_ACL(aclrtFree(reusedDevice));
        CHECK_ACL(aclrtFree(changingDevice));
        CHECK_ACL(aclrtFree(outputDevice));
        if (gatherOffsetDevice != nullptr) {
            CHECK_ACL(aclrtFree(gatherOffsetDevice));
        }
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
