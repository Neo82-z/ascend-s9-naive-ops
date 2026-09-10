import subprocess
import tempfile
import unittest

from physical_probe_support import ROOT, compile_cpp


class PhysicalProbeTest(unittest.TestCase):
    def execute(self, mode, body, threshold=16777216):
        with tempfile.TemporaryDirectory(prefix="greater-physical-") as directory:
            try:
                binary = compile_cpp(directory, body, mode=mode, threshold=threshold)
            except subprocess.CalledProcessError as error:
                self.fail(error.stdout + error.stderr)
            result = subprocess.run([str(binary)], text=True, capture_output=True)
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

    def test_threshold_boundaries_empty_overflow_and_specialization(self):
        body = r'''
int main() {
 BroadcastTiling t{}; t.totalElements=16777216; t.periodRows=30;
 t.batchRows=6; t.runElements=1920; t.otherRowStep=1920;
 using K=std::integral_constant<BroadcastKey,BroadcastKey::INNER_RUN_REUSED_SELF_PIPELINE>;
 assert(!(PhysicalProbeMatches<K::value,int8_t>(t)));
 assert(!(PhysicalProbeMatches<BroadcastKey::INNER_RUN_REUSED_OTHER_PIPELINE,int32_t>(t)));
#if CONFIG_GREATER_PHYSICAL_PROBE == 1
 assert((PhysicalProbeMatches<K::value,int32_t>(t)));
 t.periodRows=24; assert(!(PhysicalProbeMatches<K::value,int32_t>(t)));
 t.periodRows=25; assert((PhysicalProbeMatches<K::value,int32_t>(t)));
 t.periodRows=UINT64_MAX; assert((PhysicalProbeMatches<K::value,int32_t>(t)));
 t.batchRows=0; assert(!(PhysicalProbeMatches<K::value,int32_t>(t)));
 t.batchRows=6; t.periodRows=0; assert(!(PhysicalProbeMatches<K::value,int32_t>(t)));
#elif CONFIG_GREATER_PHYSICAL_PROBE == 4
 t.tileElements=0; assert(!(PhysicalProbeMatches<K::value,int32_t>(t)));
 t.tileElements=64; assert((PhysicalProbeMatches<K::value,int32_t>(t)));
 t.tileElements=1024; assert((PhysicalProbeMatches<K::value,int32_t>(t)));
 t.tileElements=1025; assert(!(PhysicalProbeMatches<K::value,int32_t>(t)));
 t.tileElements=1088; assert(!(PhysicalProbeMatches<K::value,int32_t>(t)));
 t.tileElements=1024;
 assert(!(PhysicalProbeMatches<BroadcastKey::CONTIGUOUS,int32_t>(t)));
 assert(!(PhysicalProbeMatches<K::value,float>(t)));
#elif CONFIG_GREATER_PHYSICAL_PROBE == 2
 assert((PhysicalProbeMatches<K::value,int32_t>(t)));
 t.batchRows=7; assert(!(PhysicalProbeMatches<K::value,int32_t>(t)));
 t.batchRows=0; assert(!(PhysicalProbeMatches<K::value,int32_t>(t)));
#else
 assert(!(PhysicalProbeMatches<K::value,int32_t>(t)));
 constexpr auto D=BroadcastKey::CONTIGUOUS;
 assert(!(PhysicalProbeMatches<D,int32_t>(t)));
 t.totalElements=CONFIG_GREATER_PHYSICAL_PROBE_MIN_ELEMENTS-1;
 assert(!(PhysicalProbeMatches<D,float>(t)));
 ++t.totalElements; assert((PhysicalProbeMatches<D,float>(t)));
 ++t.totalElements; assert((PhysicalProbeMatches<D,float>(t)));
 assert(!(PhysicalProbeMatches<BroadcastKey::ALIGNED_ONE_TILE,float>(t)));
#endif
 t.totalElements=0;
 assert(!(PhysicalProbeMatches<K::value,int32_t>(t)));
 assert(!(PhysicalProbeMatches<BroadcastKey::CONTIGUOUS,float>(t)));
}
'''
        for mode in (1, 2, 3, 4):
            with self.subTest(mode=mode):
                self.execute(mode, body)
        for threshold in (8388608,33554432):
            self.execute(3, body, threshold)

    def test_actual_host_produces_hit_and_miss_for_both_key10_questions(self):
        body = r'''
int main() {
 for(int r : {1024,1920}) {
  LayoutIR layout; LoweredPlan plan;
  assert(BuildLayoutIR(gert::Shape{{1280,1,r}},gert::Shape{{1280,30,r}},
                       ge::DT_INT32,ge::DT_INT32,layout));
  assert(LowerLayout(layout,TargetInfo{40,192*1024},plan));
  assert(plan.tilingKey==10 && plan.blockDim==40);
  const auto &t=plan.tiling;
  assert(t.tileElements==r && t.runElements==r && t.periodRows==30);
  assert(t.batchRows==(r==1024 ? 12U : 6U));
  assert(t.segmentCount==1 && t.otherRowStep==t.runElements);
  bool hit=PhysicalProbeMatches<BroadcastKey::INNER_RUN_REUSED_SELF_PIPELINE,int32_t>(t);
  assert(hit==(r==1920));
 }
}
'''
        for mode in (1,2):
            self.execute(mode, body)

    def test_actual_dense_metadata_has_no_logical_gap_in_contiguous_changing_run(self):
        # This guards the decision to OMIT the previously proposed row-gap
        # census. Source reasoning still defines the general invariant.
        self.execute(1, r'''
int main() {
 unsigned checked=0;
 for(int code=0;code<1296;++code) {
  int q=code; gert::Shape a,b;
  for(int axis=0;axis<4;++axis) {
   int d=q%6; q/=6; int extent=(d%2)+2; int kind=d/2;
   a.dims.push_back(kind==1 ? 1 : extent);
   b.dims.push_back(kind==2 ? 1 : extent);
  }
  a.dims.push_back(64); b.dims.push_back(64);
  BroadcastTiling t{};
  assert(BuildBroadcastMetadata(a,b,t));
  if(!BuildInnerRunMetadata(t)) continue;
  if(t.otherMode==1 && t.otherRowStep!=0) {
   assert(t.otherRowStep==t.runElements); ++checked;
  }
 }
 assert(checked>100);
}
''')

    def test_tile_probe_separates_confirmed_regime_proxies(self):
        self.execute(4, r'''
int main() {
 for (int r : {1024,1792}) {
  int period=r==1024 ? 49 : 30;
  LayoutIR layout{}; LoweredPlan plan{};
  assert(BuildLayoutIR(gert::Shape{{800,1,r}},gert::Shape{{800,period,r}},
                       ge::DT_INT32,ge::DT_INT32,layout));
  assert(LowerLayout(layout,TargetInfo{40,192*1024},plan));
  const auto&t=plan.tiling;
  assert(plan.tilingKey==10 && plan.blockDim==40 && t.tileElements==r);
  assert(t.batchRows==(r==1024 ? 12U : 7U));
  assert(t.periodRows>4*t.batchRows && t.batchRows>6);
  bool hit=PhysicalProbeMatches<BroadcastKey::INNER_RUN_REUSED_SELF_PIPELINE,int32_t>(t);
  assert(hit==(r==1024));
 }
}
''')


if __name__ == "__main__":
    unittest.main()
