#include <arpa/inet.h>
#include <errno.h>
#include <netinet/in.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <strings.h>
#include <sys/socket.h>
#include <time.h>
#include <unistd.h>

struct res {
    int ok;
    int pred_n;
    int prompt_n;
    double pp;
    double server_tg;
    double t_start;
    double t_first;
    double t_last;
    double t_done;
    char err[256];
};

static int g_port;
static char *g_body;
static pthread_barrier_t g_bar;
static struct res *g_res;

static double now_s(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec / 1e9;
}

static int send_all(int fd, const char *p, size_t n) {
    while (n > 0) {
        ssize_t w = send(fd, p, n, 0);
        if (w <= 0) return -1;
        p += w;
        n -= (size_t)w;
    }
    return 0;
}

static void *worker(void *arg) {
    int idx = (int)(long)arg;
    struct res *r = &g_res[idx];
    memset(r, 0, sizeof(*r));
    int fd = socket(AF_INET, SOCK_STREAM, 0);
    if (fd < 0) { snprintf(r->err, sizeof(r->err), "socket: %s", strerror(errno)); return NULL; }
    struct sockaddr_in a;
    memset(&a, 0, sizeof(a));
    a.sin_family = AF_INET;
    a.sin_port = htons((unsigned short)g_port);
    a.sin_addr.s_addr = inet_addr("127.0.0.1");
    pthread_barrier_wait(&g_bar);
    r->t_start = now_s();
    if (connect(fd, (struct sockaddr *)&a, sizeof(a)) != 0) {
        snprintf(r->err, sizeof(r->err), "connect: %s", strerror(errno));
        close(fd);
        r->t_done = now_s();
        return NULL;
    }
    char head[512];
    int hn = snprintf(head, sizeof(head),
        "POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\n"
        "Authorization: Bearer sk-g4bench\r\nContent-Type: application/json\r\n"
        "Content-Length: %zu\r\nConnection: close\r\n\r\n", strlen(g_body));
    if (send_all(fd, head, (size_t)hn) != 0 || send_all(fd, g_body, strlen(g_body)) != 0) {
        snprintf(r->err, sizeof(r->err), "send failed");
        close(fd);
        r->t_done = now_s();
        return NULL;
    }
    size_t cap = 262144, len = 0, line_start = 0;
    char *buf = malloc(cap);
    if (!buf) { snprintf(r->err, sizeof(r->err), "oom"); close(fd); return NULL; }
    for (;;) {
        char tmp[8192];
        ssize_t n = recv(fd, tmp, sizeof(tmp), 0);
        if (n < 0) {
            if (errno == EINTR) continue;
            snprintf(r->err, sizeof(r->err), "recv: %s", strerror(errno));
            break;
        }
        if (n == 0) break;
        if (len + (size_t)n + 1 > cap) {
            cap *= 2;
            char *nb = realloc(buf, cap);
            if (!nb) { snprintf(r->err, sizeof(r->err), "oom"); break; }
            buf = nb;
        }
        memcpy(buf + len, tmp, (size_t)n);
        len += (size_t)n;
        buf[len] = 0;
        for (;;) {
            char *nl = memchr(buf + line_start, '\n', len - line_start);
            if (!nl) break;
            size_t line_len = (size_t)(nl - (buf + line_start));
            char *line = buf + line_start;
            line_start = (size_t)(nl - buf) + 1;
            if (line_len >= 5 && strncmp(line, "data:", 5) == 0) {
                double t = now_s();
                if (memmem(line, line_len, "\"content\":\"", 11) != NULL && r->t_first == 0.0)
                    r->t_first = t;
                if (memmem(line, line_len, "\"usage\"", 7) != NULL ||
                    memmem(line, line_len, "\"timings\"", 9) != NULL)
                    r->t_last = t;
            }
            (void)line_len;
        }
    }
    close(fd);
    r->t_done = now_s();
    if (r->t_last == 0.0) r->t_last = r->t_done;
    if (r->t_first == 0.0) r->t_first = r->t_start;
    buf[len] = 0;
    char *p;
    if ((p = strstr(buf, "\"predicted_n\":")) != NULL) r->pred_n = atoi(p + 14);
    if ((p = strstr(buf, "\"prompt_n\":")) != NULL) r->prompt_n = atoi(p + 11);
    if ((p = strstr(buf, "\"prompt_per_second\":")) != NULL) r->pp = atof(p + 20);
    if ((p = strstr(buf, "\"predicted_per_second\":")) != NULL) r->server_tg = atof(p + 23);
    r->ok = (r->pred_n > 0 && r->prompt_n > 0 && r->t_first > 0.0);
    if (!r->ok && r->err[0] == 0) {
        snprintf(r->err, sizeof(r->err), "bad response: %.200s", buf);
    }
    free(buf);
    return NULL;
}

int main(int argc, char **argv) {
    if (argc != 5) {
        fprintf(stderr, "usage: %s PORT PAR PROMPT_FILE MAX_TOKENS\n", argv[0]);
        return 2;
    }
    g_port = atoi(argv[1]);
    int par = atoi(argv[2]);
    int max_tokens = atoi(argv[4]);
    if (par < 1 || par > 16) { fprintf(stderr, "bad par\n"); return 2; }
    FILE *f = fopen(argv[3], "rb");
    if (!f) { perror("fopen prompt"); return 2; }
    fseek(f, 0, SEEK_END);
    long fl = ftell(f);
    fseek(f, 0, SEEK_SET);
    char *prompt = malloc((size_t)fl + 1);
    if (!prompt) return 2;
    size_t got = fread(prompt, 1, (size_t)fl, f);
    fclose(f);
    prompt[got] = 0;
    /* Strip characters that would break the tiny JSON builder. */
    size_t w = 0;
    for (size_t i = 0; i < got; i++) {
        char c = prompt[i];
        if (c == '\n' || c == '\r' || c == '"' || c == '\\') c = ' ';
        prompt[w++] = c;
    }
    prompt[w] = 0;
    size_t bl = (size_t)w + 256 + (size_t)max_tokens;
    g_body = malloc(bl);
    if (!g_body) return 2;
    snprintf(g_body, bl,
        "{\"messages\":[{\"role\":\"user\",\"content\":\"%s\"}],"
        "\"temperature\":0,\"max_tokens\":%d,\"stream\":true}", prompt, max_tokens);
    g_res = calloc((size_t)par, sizeof(*g_res));
    pthread_t th[16];
    pthread_barrier_init(&g_bar, NULL, (unsigned)par);
    double t0 = now_s();
    for (int i = 0; i < par; i++) pthread_create(&th[i], NULL, worker, (void *)(long)i);
    for (int i = 0; i < par; i++) pthread_join(th[i], NULL);
    double wall = now_s() - t0;
    int sum_n = 0, min_pred = 1 << 30, max_pred = 0, min_prompt = 1 << 30, max_prompt = 0;
    double min_first = 1e18, max_last = 0.0, max_done = 0.0;
    double min_start = 1e18, max_first = 0.0;
    double min_pp = 1e18, max_pp = 0.0;
    long sum_prompt = 0;
    int ok_all = 1;
    for (int i = 0; i < par; i++) {
        struct res *r = &g_res[i];
        if (!r->ok) ok_all = 0;
        sum_n += r->pred_n;
        sum_prompt += r->prompt_n;
        if (r->pred_n < min_pred) min_pred = r->pred_n;
        if (r->pred_n > max_pred) max_pred = r->pred_n;
        if (r->prompt_n < min_prompt) min_prompt = r->prompt_n;
        if (r->prompt_n > max_prompt) max_prompt = r->prompt_n;
        if (r->t_first < min_first) min_first = r->t_first;
        if (r->t_last > max_last) max_last = r->t_last;
        if (r->t_done > max_done) max_done = r->t_done;
        if (r->t_start < min_start) min_start = r->t_start;
        if (r->t_first > max_first) max_first = r->t_first;
        if (r->pp < min_pp) min_pp = r->pp;
        if (r->pp > max_pp) max_pp = r->pp;
        double dec = r->t_last - r->t_first;
        double tg = dec > 0 ? (double)r->pred_n / dec : 0.0;
        printf("  req%d ok=%d pred_n=%d prompt_n=%d pp=%.1f server_tg=%.2f first_rel=%.2f decode_s=%.2f tg_req=%.2f t_done_rel=%.2f%s%s\n",
            i + 1, r->ok, r->pred_n, r->prompt_n, r->pp, r->server_tg,
            r->t_first - r->t_start, dec, tg, r->t_done - r->t_start,
            r->err[0] ? " err=" : "", r->err[0] ? r->err : "");
    }
    double dec_wall = max_last - min_first;
    double agg = dec_wall > 0 ? (double)sum_n / dec_wall : 0.0;
    double pref_wall = max_first - min_start;
    double pref_agg = pref_wall > 0 ? (double)sum_prompt / pref_wall : 0.0;
    double pref_stream = pref_agg / par;
    printf("SUMMARY par=%d ok=%d prompt_n=%d..%d pred_n=%d..%d sum_pred=%d wall=%.2f prefill_wall=%.2f prefill_agg=%.1f prefill_stream=%.1f min_pp=%.1f max_pp=%.1f decode_wall=%.2f agg_tg=%.2f\n",
        par, ok_all, min_prompt, max_prompt, min_pred, max_pred, sum_n, wall,
        pref_wall, pref_agg, pref_stream, min_pp, max_pp, dec_wall, agg);
    return 0;
}
