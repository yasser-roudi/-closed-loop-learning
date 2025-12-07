#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Thu Feb  6 14:52:07 2025

@author: giovannidisarra
"""

import numpy as np
from sampling_functions import sampling_functions
from sampling_functions import cumulant_relu
import pdb

def blocked_gibbs(Ndata, theta, samplehidden, vw=0):
    
    Nv,Nh=theta["W"].shape
    W = theta["W"]
    b = theta["b"]
    c = theta["c"]
    #Nv=Nv-1
    #Nh=Nh-1
    Nequil = int(1e4) #that means 1e4 upgrades of the whole system for equilibrium
    Int = 500 #20 whole system update between one measurement and the other
    Navg = Ndata*Int

    #initial configuration of visibles
    #v = np.zeros(Nv)
    v = np.random.randint(0,1, size=Nv)
    #v = np.array([float(np.random.uniform()>0.5) for i in v])

    #######################INITIAL LOOP FOR EQUILIBRIUM #####################
    for j in range(Nequil):
        i_h = np.dot(v,W)-c
        h = samplehidden(i_h)[0]
        
        i_v = np.dot(h,W.T) + b

        v=np.random.uniform(size=Nv)<(1./(1+np.exp(-i_v)))[0]
        v = np.array(v, dtype =int)
        #v=np.array([int(i) for i in v])

#    %%%%%%%%%%%%%%%%%%%%%% LOOP AFTER EQUILIBRIUM %%%%%%%%%%%%%%%%%%%%%%%%%%%%%
    v_big = np.zeros((Ndata,Nv))
    h_big = np.zeros((Ndata,Nh))
    mu = 0
    print('cicli: da',Nequil,'a',Nequil+Navg)
    for j in range(Nequil, Nequil + Navg):
        #collect data at intervals of Int
        if j%Int == 0:
            v_big[mu,:] = v
            h_big[mu,:] = h
            mu = mu + 1
        
        #sample hidden layer from visible
        
        i_h =  np.dot(v,W) - c
        h = samplehidden(i_h)[0]

        #sample visible layer from hidden
        i_v = np.dot(h,W.T) + b
        
        v=np.random.uniform(size=Nv)<(1./(1+np.exp(-i_v)))
        v = np.array(v, dtype =int)

    #     %%%%%%%%%%%%%%%%%%% END OF LOOP AFTER EQUILIBRIUM %%%%%%%%%%%%%%%%%%%%%%%%
    #final estimates of magnetisation and correlation
    mf_v = np.mean(v_big,axis=0)
    Cf_v = np.dot(v_big.T,v_big)/Ndata
    mf_h = np.mean(h_big,axis=0)
    Cf_h = np.dot(h_big.T,h_big)/Ndata
    return v_big, h_big


def k_gibbs_steps(v0,theta,K,samplehidden):
    
    b = theta["b"]
    c = theta["c"]
    W = theta["W"]
    
    m,Nv = v0.shape
    v = v0
    
    for k in range(K):
        i_h =  np.matmul(v,W)-c
        h = samplehidden(i_h)
        i_v = np.matmul(h,W.T) + b
        v = (np.random.uniform(size=(m,Nv))<(1./(1+np.exp(-i_v)))).astype(float)
    return v,h


def AIS(theta,activation_function,numruns,vbeta,S):
    # Version 1.000
    #
    # Code provided by Ruslan Salakhutdinov
    #
    # Permission is granted for anyone to copy, use, modify, or distribute this
    # program and accompanying programs and documents for any purpose, provided
    # this copyright notice is retained and prominently displayed, along with
    # a note saying that the original programs are available from our
    # web page.
    # The programs and documents are distributed without any warranty, express or
    # implied.  As the programs were written for research purposes only, they have
    # not been tested to the degree that would be advisable in any important
    # application.  All use of these programs is entirely at the user's own risk.#
    # vishid    -- a matrix of RBM weights [numvis, numhid]
    # hidbiases -- a row vector of hidden  biases [1 numhid]
    # visbiases -- a row vector of visible biases [1 numvis]
    # numruns   -- number of AIS runs
    # beta      -- a row vector containing beta's
    # batchdata -- the data that is divided into batches (numcases numdims numbatches)#
    # Note: The training data, batchdata, is only used to create base-rate model.
    # If batchdata is not present, initial distribution will be uniform.
    # Thanks to Nicolas Le Roux for pointing out ways of making this code faster.
    
    W=theta["W"]
    b=theta["b"]
    c=theta["c"]
    Nv=W.shape[0]
    
    if (str(activation_function)=='linear'):
        K_plus_A = lambda x,c: np.square(np.subtract(x,c))/2 + 0.5*np.log(2*np.pi)*np.ones(x.shape)
    elif (str(activation_function)=='relu'):
        K_plus_A = lambda x,c: cumulant_relu(x,c) + np.square(c)/2 + 0.5*np.log(np.pi/2)*np.ones(x.shape)
    elif (str(activation_function)=='step'):
        K_plus_A = lambda x,c: np.log(1.+np.exp(np.subtract(x,c)))
    elif (str(activation_function)=='poisson'):
        K_plus_A = lambda x,c: np.exp(np.subtract(x,c))

    samplehidden=sampling_functions(activation_function)[0]
    p=np.mean(S,axis=0)
    epsilon=1e-12
    b_ind=np.array([np.log(p+epsilon)-np.log(1-p-epsilon)])
    
    numcases=numruns
    b_ind_rep = np.repeat(b_ind,numcases,axis=0) #biases of base-rate model.
    c_rep = np.repeat(c,numcases,axis=0)
    b_rep = np.repeat(b,numcases,axis=0)
    log_w = np.zeros((numcases,1))

    v = 1./(1+np.exp(-b_ind)) > np.random.uniform(size=(numcases,Nv))

    bv_ind = np.dot(v,b_ind.T)
    bv = np.dot(v,b.T)

    log_w  =  log_w - (bv_ind + np.sum(K_plus_A(np.zeros(c.shape),np.zeros(c.shape)),axis=1))
    tt=1
    #-------------------- The CORE of an AIS RUN --------------------
    for beta in vbeta[1:-1]:
        tt=tt+1
        #update the log-estimate with '+ log(p_k(v_k))'
        log_w  =  log_w + np.dot((1-beta),bv_ind) + np.dot(beta,bv) + np.sum(K_plus_A(np.dot(np.dot(beta,v),W),np.dot(beta,c)),axis=1).reshape(numcases,1)
        
        #sample hidden nodes
        i_h = np.dot(v,W) - c

        z = samplehidden(beta*i_h)

        #sample visible nodes and update relevant quantities
        i_v = np.dot(z,W.T) + b

        v = 1./(1 + np.exp(-np.dot((1-beta),b_ind) - np.dot(beta,i_v))) > np.random.uniform(size=(numcases,Nv))
    
        bv_ind = np.dot(v,b_ind.T)

        bv = np.dot(v,b.T)

        #update the log-estimate with '- log(p_k(v_{k+1}))'
        log_w  =  log_w - ((1-beta)*bv_ind + beta*bv + np.sum(K_plus_A(beta*np.dot(v,W),beta*c),axis=1).reshape(numcases,1))

    
    #update the log-estimate with '+ log(p_{K}(v_{K}))' where Beta(K) = 1
    log_w  = log_w +  bv + np.sum(K_plus_A(np.dot(v,W),c),axis=1).reshape(numcases,1)

    ### Compute an estimate of logZZ_est +/- 3 standard deviations.
    r_AIS = logsum(log_w,0) -  np.log(numcases)
    
    aa = np.mean(log_w,axis=0)
    #N-1 nella std
    
    logstd_AIS = np.log (np.std(np.exp ( log_w-aa))/(len(log_w)-1)) + aa - np.log(numcases)/2 # Same as computing  logstd_AIS = log(std(exp(logww(:)))/sqrt(numcases));
    logZ_ind = np.sum(np.log(1+np.exp(b_ind))) + np.sum(K_plus_A(np.zeros(c.shape),np.zeros(c.shape)),axis=1)
    logZ = r_AIS + logZ_ind
    
    logZ_up = logsum(np.concatenate((np.log(3)+logstd_AIS,r_AIS)),0) + logZ_ind
    logZ_down = logdiff(np.concatenate((np.log(3)+logstd_AIS,r_AIS)),0) + logZ_ind
    ## if ~isreal(logZZ_est_down)
    ##     logZZ_lat_comp_down = 0;
    return logZ, logZ_up, logZ_down, logZ_ind, log_w



def logsum(xx, dim):
    if len(xx[:])==1:
        ls=xx
        return ls
    xdims=xx.shape
    alpha=np.amax(xx)-np.log((2-2**(-52))*2**1023)/2.
    repdims=np.ones(len(xdims)+1)
    repdims[dim]=xdims[dim]

    ls=alpha+np.log(np.sum(np.exp(xx-alpha),dim))
    
    return ls



def logdiff(xx, dim):
    if len(xx[:])==1:
        ls=xx
        return ls
    xdims=xx.shape
    alpha=np.amax(xx)-np.log((2-2**(-52))*2**1023)/2.
    repdims=np.ones(len(xdims)+1)
    repdims[dim]=xdims[dim]
    ls=alpha+np.log(np.diff(np.exp(xx-alpha),1))
    return ls[0]