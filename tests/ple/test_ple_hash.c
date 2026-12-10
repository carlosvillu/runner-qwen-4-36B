#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "ple_host.h"
int main(void) {
    FILE *f = fopen("tests/ple/vectors.txt", "r"); if (!f) { perror("vectors"); return 1; }
    ple_host_t p; memset(&p, 0, sizeof p);
    for (int i = 0; i < 3; i++) if (fscanf(f, "%lu", &p.mult[i]) != 1) return 1;
    for (int i = 0; i < 16; i++) if (fscanf(f, "%lu", &p.size[i]) != 1) return 1;
    for (int i = 0; i < 16; i++) if (fscanf(f, "%lu", &p.off[i]) != 1) return 1;
    int nc, bad = 0, total = 0; if (fscanf(f, "%d", &nc) != 1) return 1;
    for (int c = 0; c < nc; c++) {
        int L; if (fscanf(f, "%d", &L) != 1) return 1;
        int32_t toks[64]; uint64_t rows[64 * 16], ref;
        for (int i = 0; i < L; i++) if (fscanf(f, "%d", &toks[i]) != 1) return 1;
        ple_host_reset(&p);
        /* feed in two chunks to exercise context carry-over */
        int split = L / 2;
        ple_host_rows(&p, toks, split, rows);
        ple_host_rows(&p, toks + split, L - split, rows + split * 16);
        for (int i = 0; i < L * 16; i++) { if (fscanf(f, "%lu", &ref) != 1) return 1; total++; if (ref != rows[i]) bad++; }
    }
    printf("ple hash: %d/%d mismatches over %d cases\n", bad, total, nc);
    return bad != 0;
}
