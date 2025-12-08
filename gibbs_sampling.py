#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Thu Feb  6 14:52:07 2025

@author: giovannidisarra
"""

import numpy as np
from sampling_functions import sampling_functions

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
