/* How permute/ior_lfsr.json was made (contract 0.42, P2; DESIGN_REVIEW.md §3.100): this file
   linked with IOR e4e4578's src/utilities-rand.c, unchanged, its output condensed (a case of
   more than 600 values kept as its first 32, values at chosen indices, and two sums) by
   tests/permute/README.md's recipe. IOR's own code is the definition of `ior_lfsr`. */
#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
typedef struct LFSRRange LFSRRange;
LFSRRange * u_lfsr_range_init (uint64_t blocks, uint64_t seed);
uint64_t u_lfsr_range_step (LFSRRange * range);
int main(void){
  /* n, seed, how many steps */
  uint64_t cases[][3] = {
    {1,1,4},{2,1,6},{3,2,9},{4,3,12},{5,4,15},{7,1,21},{8,2,24},{13,5,39},
    {64,1,130},{100,3,250},{255,2,520},{1000,1,2100},{4096,4,8200},{12345,7,25000},
    {16384,1,16384},{65537,3,70000},{1048576,2,4000},{3000000,9,5000}
  };
  int nc = sizeof(cases)/sizeof(cases[0]);
  printf("[\n");
  for(int c=0;c<nc;c++){
    LFSRRange *r = u_lfsr_range_init(cases[c][0], cases[c][1]);
    printf(" {\"n\": %llu, \"seed\": %llu, \"values\": [", (unsigned long long)cases[c][0], (unsigned long long)cases[c][1]);
    for(uint64_t k=0;k<cases[c][2];k++) printf("%s%llu", k?",":"", (unsigned long long)u_lfsr_range_step(r));
    printf("]}%s\n", c+1<nc?",":"");
  }
  printf("]\n");
  return 0;
}
