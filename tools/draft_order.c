/*
 * draft_order.c — writes models/draft_order.bin: a permutation of the token ids
 * (int32[vocab]) that orders the lm_head rows for the MTP draft.  The draft
 * only scores the first --draft-vocab rows, so the tokens the model actually
 * emits must come first: tokens seen in a corpus of the model's own output by
 * count (desc), then every other token by id (BPE rank, roughly frequency).
 *
 * usage: draft_order VOCAB OUT.bin < token_ids.txt   (whitespace-separated ids)
 */
#include <stdio.h>
#include <stdlib.h>

static long *g_cnt;
static int cmp(const void *a, const void *b) {
    const int x = *(const int *)a, y = *(const int *)b;
    if (g_cnt[x] != g_cnt[y]) return g_cnt[x] > g_cnt[y] ? -1 : 1;
    return x - y;
}

int main(int argc, char **argv) {
    if (argc != 3) { fprintf(stderr, "usage: %s VOCAB OUT.bin < ids\n", argv[0]); return 2; }
    const int V = atoi(argv[1]);
    g_cnt = calloc(V, sizeof *g_cnt);
    long id, n = 0, bad = 0;
    while (scanf("%ld", &id) == 1) {
        if (id >= 0 && id < V) { g_cnt[id]++; n++; } else bad++;
    }
    int *perm = malloc(sizeof(int) * V);
    for (int i = 0; i < V; i++) perm[i] = i;
    qsort(perm, V, sizeof *perm, cmp);
    int distinct = 0;
    for (int i = 0; i < V; i++) distinct += g_cnt[i] > 0;
    long cum = 0;
    for (int i = 0; i < V; i++) {
        cum += g_cnt[perm[i]];
        if (i == 4095 || i == 16383 || i == 32767 || i == 65535)
            fprintf(stderr, "  first %6d rows cover %.2f%% of the corpus\n", i + 1, 100.0 * cum / (n ? n : 1));
    }
    /* coverage of the plain id order, for comparison */
    long c65 = 0, c32 = 0;
    for (int i = 0; i < V; i++) { if (i < 65536) c65 += g_cnt[i]; if (i < 32768) c32 += g_cnt[i]; }
    fprintf(stderr, "draft_order: %ld tokens (%ld out of range), %d distinct; id order covers %.2f%% (32768) / %.2f%% (65536)\n",
            n, bad, distinct, 100.0 * c32 / (n ? n : 1), 100.0 * c65 / (n ? n : 1));
    FILE *f = fopen(argv[2], "wb");
    if (!f || fwrite(perm, sizeof(int), V, f) != (size_t)V || fclose(f)) { perror(argv[2]); return 1; }
    return 0;
}
