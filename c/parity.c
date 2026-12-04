#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include "infer.h"
extern const model_t ecg_model;
int main(void){
    int n=200;
    float *beats=malloc(sizeof(float)*n*200);
    float *ref=malloc(sizeof(float)*n*5);
    FILE *fb=fopen("c/test_beats.bin","rb");
    FILE *fr=fopen("c/ref_logits.bin","rb");
    if(!fb||!fr){printf("missing bin\n");return 2;}
    fread(beats,sizeof(float),n*200,fb); fread(ref,sizeof(float),n*5,fr);
    fclose(fb); fclose(fr);
    int agree=0; float maxerr=0;
    for(int i=0;i<n;i++){
        float logits[5];
        ecg_predict(&ecg_model, beats+i*200, logits);
        int a=ecg_argmax(logits);
        int b=0; for(int j=1;j<5;j++) if(ref[i*5+j]>ref[i*5+b]) b=j;
        if(a==b) agree++;
        for(int j=0;j<5;j++){ float e=fabsf(logits[j]-ref[i*5+j]); if(e>maxerr) maxerr=e; }
    }
    printf("C vs NumPy: agreement %d/%d (%.1f%%), max |logit err| %.5f\n",
           agree,n,100.0*agree/n,maxerr);
    free(beats);free(ref);
    return 0;
}
