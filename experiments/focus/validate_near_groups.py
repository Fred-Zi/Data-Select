"""Independent brute-force equivalence test of exact Hamming components."""
import subprocess,tempfile,json
from pathlib import Path
import numpy as np
from runtime import atomic_json

def main():
 rng=np.random.default_rng(42);h=list(rng.integers(0,2**64-1,256,dtype=np.uint64))
 base=int(h[0]);h += [base^sum(1<<b for b in bits) for bits in [(0,13,26,39),(0,13,26,39,52),(1,14,27,40),(1,14,27,40,53)]]
 # Transitive chain and distance5 pairs sharing no equal block; boundary bits.
 h += [0,15,255,(1<<63),((1<<63)|15)]
 a=np.array(sorted(set(map(int,h))),dtype='<u8');parent=list(range(len(a)))
 def find(x):
  while parent[x]!=x:parent[x]=parent[parent[x]];x=parent[x]
  return x
 for i in range(len(a)):
  for j in range(i):
   if (int(a[i])^int(a[j])).bit_count()<=4:
    x,y=find(i),find(j);parent[max(x,y)]=min(x,y)
 expected=np.array([find(i) for i in range(len(a))])
 with tempfile.TemporaryDirectory() as d:
  d=Path(d);a.tofile(d/'in');subprocess.run(['/storage/zjs/data/manifests/global_v2/near_v1/near_groups',str(d/'in'),str(d/'out')],check=True,capture_output=True)
  actual=np.fromfile(d/'out',dtype='<u4')
  assert np.array_equal(actual,expected)
 report=dict(state='passed',fixture_hashes=len(a),comparison='independent_brute_force_all_pairs',includes=['distance4_across_four_blocks','distance5_across_five_blocks','transitive_chains','most_significant_bit','zero_hash'],gpu_used=False)
 atomic_json('/storage/zjs/res/selection_v2/reports/near_group_validation.json',report);print(json.dumps(report))
if __name__=='__main__':main()
