/* server.h — OpenAI-compatible HTTP API over the qw4 runner (pure C, POSIX sockets + pthreads). */
#ifndef QW4_SERVER_H
#define QW4_SERVER_H
#include "qw4.h"
#include "tokenizer.h"

typedef struct {
    const char *host;          /* bind address ("172.17.0.1", "127.0.0.1", "0.0.0.0") */
    int port;
    const char *api_key;       /* NULL = no authentication */
    const char *model_name;    /* id reported by /v1/models and echoed in responses */
    int n_snapshots;           /* prompt-prefix snapshots kept in pinned host memory */
    tok_effort default_effort; /* when the request does not choose one */
    int verbose;
    int park_mb;               /* host memory for parked conversations (snapshot + KV rows), 0 = off */
    struct qw_vision *vis;     /* vision tower (NULL: image inputs are rejected) */
    const void *vis_sc;        /* its scratch (qw_vis_scratch *) */
    int vis_max_pixels;        /* resized image area cap */
    int hf_chat;               /* tok_chat_opts.join_text for every request */
} qw_server_cfg;

/* Serves until the process is killed. Returns non-zero on a setup error. */
int qw_serve(qw_model *m, qw_state *s, tokenizer *tk, const qw_server_cfg *cfg);

#endif
