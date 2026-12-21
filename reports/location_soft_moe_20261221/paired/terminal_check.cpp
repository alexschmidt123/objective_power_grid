// CPU terminal cross-check. Constants and positive-truth convention match the frozen scorer.
// The running negative squared error only decreases. Discard terms at least 52
// nats below the positive, bounding the omitted mass by K exp(-52).
#include <cmath>
#include <algorithm>
static inline double err(const double *th,const double *x,double y) {
    double a=th[0]-x[0],b=th[1]-x[1],c=th[2]-x[0],d=th[3]-x[1];
    double dlt=y-std::log(.1+(1./(.0001+(a*a+b*b))+1./(.0001+(c*c+d*d))));
    return 2.*dlt*dlt;
}
extern "C" void terminal(const double *truth, const double *bank,const double *action,
    const double *obs, double *out, int n,int k,int h) {
#pragma omp parallel for schedule(dynamic,1)
    for(int i=0;i<n;i++) {
        const double *x=action+2*i*h,*y=obs+i*h;
        double base=0;
        for(int t=0;t<h;t++) base+=err(truth+i*4,x+2*t,y[t]);
        double sum=1;
        for(int j=0;j<k;j++) {
            double cost=0;
            for(int t=0;t<h && cost<base+52.;t++)
                cost+=err(bank+4*j,x+2*t,y[t]);
            if(cost<base+52.) sum+=std::exp(base-cost);
        }
        out[i]=std::log(k+1.)-std::log(sum);
    }
}
