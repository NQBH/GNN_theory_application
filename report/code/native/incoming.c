/* Receiver-oriented typed weighted message passing on an arc list.
 * Input: n m R, then n signed scalar states, then m triples and weights
 * s t relation weight.  Output: n rows, R integer sums per row.
 * Bounds ensure |sum| <= 100000 * 10000^2 in int64_t. */
#include <errno.h>
#if __STDC_VERSION__ <= 201710L
#error "Use C23 mode with stdckdint.h; no C17 fallback."
#endif
#include <stdckdint.h>
#include <stdint.h>
#include <inttypes.h>
#include <stdio.h>
#include <stdlib.h>
#include <ctype.h>
static bool integer(long lo, long hi, long *out) {
    char buf[64], *end; size_t k = 0; int c;
    do { c=getchar(); } while (c!=EOF && isspace(c));
    while(c!=EOF && !isspace(c)) {
        if(k+1>=sizeof buf) return false;
        buf[k++]=(char)c; c=getchar();
    }
    if(!k) return false;
    buf[k]=0; errno=0;
    long v=strtol(buf,&end,10);
    if(errno || end!=buf+k || v<lo || v>hi) return false;
    *out=v; return true;
}
int main(void) {
    long n,m,r;
    if(!integer(1,4096,&n) || !integer(0,100000,&m) || !integer(1,32,&r)) return 2;
    int64_t *x = calloc((size_t)n,sizeof(*x)), *y = calloc((size_t)n*(size_t)r,sizeof(*y));
    if(!x || !y){free(x);free(y);return 2;}
    int status=2;
    for(long i=0;i<n;++i){long a;if(!integer(-10000,10000,&a)) goto done; x[i]=a;}
    for(long a=0;a<m;++a){
        long s,t,k,w;
        if(!integer(0,n-1,&s)||!integer(0,n-1,&t)||!integer(0,r-1,&k)||!integer(-10000,10000,&w)) goto done;
        int64_t term;
        if (ckd_mul(&term, x[s], w) || ckd_add(&y[t*r+k], y[t*r+k], term)) goto done;
    }
    int c; do {c=getchar();} while(c!=EOF && isspace(c));
    if(c!=EOF) goto done;
    for(long t=0;t<n;++t){
        for(long k=0;k<r;++k) printf("%s%" PRId64,k?" ":"",y[t*r+k]);
        putchar('\n');
    }
    status=0;
done:
    free(x);free(y);return status;
}
