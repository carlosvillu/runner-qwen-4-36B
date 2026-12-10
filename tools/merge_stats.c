/* merge_stats.c — expert_stats.bin for the MTP head: keeps the 40 layer counts of OLD and appends the MTP
 * layer counts of NEW (a --spec --profile run), scaled to the mean per-layer total of OLD (the MTP layer
 * runs about as many rows per generated token as a regular layer).
 * usage: merge_stats OLD NEW OUT   (E = 256, L = 40) */
#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
int main(int argc, char **argv) {
    enum { E = 256, L = 40 };
    if (argc != 4) { fprintf(stderr, "usage: %s OLD NEW OUT\n", argv[0]); return 2; }
    uint64_t *a = calloc((L + 1) * E, 8), *b = calloc((L + 1) * E, 8);
    FILE *f = fopen(argv[1], "rb"); if (!f || fread(a, 8, L * E, f) != L * E) { perror(argv[1]); return 1; } fclose(f);
    f = fopen(argv[2], "rb"); if (!f || fread(b, 8, (L + 1) * E, f) != (L + 1) * E) { perror(argv[2]); return 1; } fclose(f);
    double ta = 0, tm = 0;
    for (int i = 0; i < L * E; i++) ta += (double)a[i];
    for (int e = 0; e < E; e++) tm += (double)b[L * E + e];
    if (tm <= 0) { fprintf(stderr, "no MTP counts in %s\n", argv[2]); return 1; }
    const double sc = ta / L / tm;
    for (int e = 0; e < E; e++) a[L * E + e] = (uint64_t)((double)b[L * E + e] * sc + 0.5);
    f = fopen(argv[3], "wb"); if (!f || fwrite(a, 8, (L + 1) * E, f) != (L + 1) * E || fclose(f)) { perror(argv[3]); return 1; }
    fprintf(stderr, "merged: layer total %.0f, MTP total %.0f (scale %.3f)\n", ta / L, tm, sc);
    return 0;
}
