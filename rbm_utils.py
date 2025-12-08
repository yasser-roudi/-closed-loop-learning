#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Thu Jun 27 15:35:05 2024

@author: giovannidisarra
"""

import numpy as np
import matplotlib.pyplot as pl
import math
from scipy.special import erf
from scipy.special import binom
from matplotlib.ticker import MaxNLocator
from scipy.optimize import fsolve
from itertools import product
from itertools import combinations
import random
from scipy.special import binom
import time
import json
import pickle
import copy
from sampling_functions import sampling_functions
from gibbs_sampling import k_gibbs_steps
from gibbs_sampling import blocked_gibbs


import warnings
warnings.filterwarnings("ignore")

def decomp(states,k,N):
    dec_s=states>0.
    s_= np.array([int(d) for d in np.binary_repr(k+1,width=N)])
    dec_s[dec_s!=0]=s_
    return dec_s

class RBM:
    
    def __init__(self, N, M, gt_mean, gt_std, activation_function, hidden_bias = True, visible_bias = False, init = True, noise = 0.):
        
        """
        Initialize the RBM with the given number of visible and hidden units.
        
        Args:
            N (int): Number of visible units.
            M (int): Number of hidden units.
            activation_function (str): activation function of the hidden nodes
            hidden_bias (bool): define c as the hidden biases. If False, hidden biases are set to 0 and excluded from training.
            init (bool): initialize the network. If False, the parameters can be arbitrarily defined.
            noise (float): standard deviation of the gaussian noise added to the ground truth initialization.
        """
        
        self.N = N
        self.M = M
        
        if init:
            std = 0.01
            
            # Initialize weights and biases
            self.W = np.random.normal(gt_mean, std, size=(N,M))
            self.b = np.random.normal(gt_mean, std, size=(1,N))
            self.c = np.random.normal(gt_mean, std, size=(1,M))
            
            if not hidden_bias:
                self.c = np.zeros((1,M))
                
        else:
            
            # Initialize weights and biases
            self.W = np.random.normal(gt_mean, gt_std, size=(N,M))
            self.b = np.random.normal(gt_mean, gt_std, size=(1,N))
            self.c = np.random.normal(gt_mean, gt_std, size=(1,M))
            
            if not hidden_bias:
                self.c = np.zeros((1,M))
            if not visible_bias:
                self.b = np.zeros((1,N))
            
        self.activation_function = activation_function
            
            
    def compute_Z_llh(self, v, H_d, Z_d, rbm_gt, ground_truth = 'lg', if_plot = False, tit=''):
        
        '''
        Compute partition function and log-likelihood of the rbm with respect to lattice gas or generative rbm distribution.
        
        Parameters
        ----------
        v: visible configurations
        H_d : energy of the single states for the lattice gas model
        Z_d : partition function of the lattice gas model
        rbm_gt : ground truth rbm
        ground_truth: can be set to 'lg' for lattice gas and 'rbm' for generative rbm
        
        Returns
        -------
        S : energy of the single states for the rbm 
        Z_RBM : partition function of the rbm
        llh : log-likelihood <ln p_rbm>_p_gt
        
        '''
        
        W = self.W
        b = self.b
        c = self.c
        
        activation_function = self.activation_function
        
        if (str(activation_function)=='linear'):
            K = lambda x,c: np.square(x)/2 -np.multiply(x,c)
        
        bv = np.dot(b, v.T)
        i_v = np.dot(v, W)
        S = - bv - np.sum(K(i_v, c).T, axis = 0)

        Z_RBM = np.sum(np.exp(-S))

        if ground_truth == 'lg':
            
            #compute exact log-likelihood of the RBM parameters with respect to the data distribution
            llh = np.dot(np.exp(-H_d.T), -S.T)/Z_d - np.log(Z_RBM)
            
            if if_plot:
                
                y = np.exp(-S)/Z_RBM
                x = np.exp(-H_d)/Z_d
                
                
        elif ground_truth == 'rbm' or ground_truth == 'rbm_3body':
            
            W_gt = rbm_gt.W
            b_gt = rbm_gt.b
            c_gt = rbm_gt.c
            
            bv_gt = np.dot(b_gt, v.T)
            i_v_gt = np.dot(v, W_gt)
            S_gt = - bv_gt - np.sum(K(i_v_gt, c_gt).T, axis = 0)
            Z_gt = np.sum(np.exp(-S_gt))
            
            llh = np.dot(np.exp(-S_gt), -S.T)/Z_gt - np.log(Z_RBM)
            
            if if_plot:
                
                y = np.exp(-S)/Z_RBM
                x = np.exp(-S_gt)/Z_gt
        
        if if_plot:
            
            fig, ax = pl.subplots(figsize=(8,8))
            ax.set_title(tit, fontsize = 30)
            ax.set_title(r''+tit, pad=10, fontsize = 30)
            #dasht = np.arange(x[0], x[-1], 0.01)
            #ax.plot(dasht,dasht, lw = 2, color='black', ls='dashed')
            ax.scatter(x, y, s = 100, label = r'$\langle \ln \; p_{RBM} \rangle_{gt}=$'+str(np.round(llh[0,0], decimals=3)))
            ax.set_ylabel('RBM state probability', fontsize = 30)
            ax.set_xlabel('ground truth state probability', fontsize = 30)
            ax.tick_params(labelsize=25)
            pl.grid(True)
            pl.legend(fontsize = 30)
            pl.savefig('figures/initial_RBM_prob_'+str(activation_function)+'.png', dpi=300, bbox_inches='tight')
            pl.show()
            
            fig, ax = pl.subplots(figsize=(8,8))
            #ax.set_title(tit, pad=10, fontsize = 30)
            #dasht = np.arange(x[0], x[-1], 0.01)
            #ax.plot(dasht,dasht, lw = 2, color='black', ls='dashed')
            ax.scatter(x, y, s = 100, label = r'$\langle \ln \; p_{RBM} \rangle_{gt}=$'+str(np.round(llh[0,0], decimals=3)))
            ax.set_ylabel('RBM state probability', fontsize = 30)
            ax.set_xlabel('ground truth state probability', fontsize = 30)
            pl.yscale('log')
            pl.xscale('log')
            ax.tick_params(labelsize=25)
            pl.grid(True)
            pl.savefig('figures/initial_RBM_logprob_'+str(activation_function)+'.png', dpi=300, bbox_inches='tight')
            pl.show()
        
        return S, Z_RBM, llh[0,0]
    
    def pseudolikelihood(self, v, activation):
        
        b=self.b
        c=self.c
        W=self.W
        
        N,Nh=W.shape
        
        T = v.shape[0] #size of the mini-batch
        
        if (str(activation)=='linear'):
            K = lambda x: np.square(x)/2 -np.multiply(x,c)
        elif (str(activation)=='relu'):
            K = lambda x: cumulant_relu(x,c)
        elif (str(activation)=='step'):
            K = lambda x: np.log(1.+np.exp(x-c))
        elif (str(activation)=='exponential'):
            K = lambda x: np.multiply(np.exp(-c),(np.exp(x)-1))
        
        #---main loop---
        PSL=0

        for vt in v:
            x_plus_i = np.zeros((N,Nh))
            x_minus_i = np.zeros((N,Nh))
            
            for i in range(N):
                
                vt2 = copy.copy(vt)
                vt2[i]=1
                x_plus_i[i,:] = np.dot(vt2,W)
                vt2[i] = 0
                x_minus_i[i,:] = np.dot(vt2,W)
        
            DE = - b - np.sum( K ( x_plus_i ) - K ( x_minus_i ) , axis=1 )
            PSL = PSL - np.sum ( np.log ( 1 + np.exp ( np.multiply ( 2 * vt.T -1, DE ) ) ) ) / T

        return PSL
    
    def log_likelihood(self, activation, logZ, data):
        
        W=self.W
        b=self.b
        c=self.c
        
        if (str(activation)=='linear'):
            #K_plus_A = lambda x,c: np.square(np.subtract(x,c))/2 + 0.5 * np.log(2*np.pi)*np.ones(x.shape)
            K_plus_A = lambda x,c: np.square(x)/2 -np.multiply(x,c)
        elif (str(activation)=='relu'):
            K_plus_A = lambda x,c: cumulant_relu(x,c) + np.square(c)/2 + 0.5*np.log(np.pi/2)*np.ones(x.shape)
        elif (str(activation)=='step'):
            K_plus_A = lambda x,c: np.log(1.+np.exp(np.subtract(x,c)))
        elif (str(activation)=='exponential'):
            K_plus_A = lambda x,c: np.exp(np.subtract(x,c))
        
        loglikelihood = np.mean( np.dot(data, b.T) + np.array([np.sum(K_plus_A ( np.dot(data,W), c), axis=1 )]).T ) - logZ
        
        return loglikelihood
    
def reconstruction_error(S, theta, activation_function):
    
    [samplez, meanzgivenv] = sampling_functions(activation_function)
    v, h = k_gibbs_steps(S, theta, 1, samplez)
    
    recon_err = np.mean(np.sum((S - v)**2, axis=1)) # sum of squared error averaged over the batch
    
    return recon_err


def training(training_method, S, Stest, std_init, M, l_rate, maxepoch, activation_function, rbm_gt, seed,outdirectory):
    
    #read number of hidden, visibles and datalength
    Md, Nv = S.shape

    v_all = np.zeros((2**Nv, Nv), dtype =int)
    for i in range(2**Nv):
        v_all[i] = np.array([int(d) for d in np.binary_repr(int(i),width=Nv)], dtype =int).reshape(1,Nv)

    print(training_method)
    # options: 'contrastive divergence' or 'persistent contrastive
    # divergence' or 'gibbs sampling' or 'exact'
    
    m = int(S.shape[0])
   
    CD = 1

    #if (str(activation_function)=='linear'):
    #    l_rate = 6e-3
    #elif (str(activation_function)=='step'):
    #    l_rate = 6e-3
    #elif (str(activation_function)=='relu'):
    #    l_rate = 2e-3
    #elif (str(activation_function)=='poisson'):
    #    l_rate = 1e-3

  #  print('size of the mini-batch =',m)
    nbatches = int(np.ceil(Md/m))
  #  print("nbatches:", nbatches)

    batchdata = np.zeros((m,Nv,nbatches))
    
    eta_f = l_rate
    eta = l_rate
    
    learning_rate_option = 'adaptive'
    # options: 'fixed' or 'exp_decay' or 'adaptive';
    if (str(learning_rate_option)=='exp_decay'):
        eta_f=5e-4
        startdecay=6e3
        stopdecay=12e3
        r= 1 + np.true_divide(np.log(eta_f/l_rate),stopdecay-startdecay)
    
    #subdivide the data in mini-batches
   # print(m,Nv,nbatches)
    for i in range(nbatches):
        inn = i*m
        
        fin = (i+1)*m
        
        if fin <= Md:
            x = np.arange(inn, fin)
        else:
            #attenzione a questa riga
            x = np.concatenate((np.arange(inn,Md),np.arange(fin%Md)))
        batchdata[:,:,i] = S[x,:]

    #sampling functions for the selected activation function
    [samplez, meanzgivenv] = sampling_functions(activation_function)

    #initializations
    start0=time.time()
    epoch = 1
    batch = 1

    maxPSL = -np.inf
    minREC = np.inf
    restart=False
    restartpersistent = False
    
    #parameter initialization
    rbm, theta, PSLv, PSLv_test, grads, grads_max = parameters_initialization( S, Nv, M, maxepoch, std_init)
    
    reconstruction = []
#    %%%%%%%%% --- MAIN LOOP --- %%%%%%%%%%%%%%%%%%%

    plot_each = maxepoch
    
    while epoch <= maxepoch:
        
        start1=time.time()
        # adaptive learning rate
        if (str(learning_rate_option)=='adaptive'):
            CD = int(np.ceil(epoch/10))
            eps_w = l_rate/CD
            eps_b = l_rate/CD
            eps_c = l_rate/CD
        
        #loop on batches
        while batch <= nbatches:
            iterations = nbatches*(epoch-1) + batch

            #mini-batch data
            v0 = batchdata[:,:,batch-1]
    
            if (iterations==1) or (str(training_method)=='persistent contrastive divergence') and restartpersistent:
                v=v0
                restartpersistent=False
        
            #learning with Contrastive Divergence CD-k
            if str(training_method)=='contrastive divergence':
                v,z = k_gibbs_steps(v0, theta, CD, samplez)
            elif str(training_method)=='persistent contrastive divergence':
                v,z = k_gibbs_steps(v, theta, CD, samplez)
            elif str(training_method)=='gibbs_sampling':
                v,z = blocked_gibbs(m, theta, samplez)
            if str(training_method)=='exact':
                A_s, Z_s,_ = rbm.compute_Z_llh( v_all, 0., 0., rbm, ground_truth ='rbm', if_plot=False)
                prob_state = np.exp(-A_s[0])/Z_s
                S_i = np.random.choice(2**Nv, m, p = prob_state)
                v = v_all[S_i]
                _,z = k_gibbs_steps(v_all, theta, 1, samplez)
            
            theta_back = theta
            v_back = v
            z_back = z
            
            #evaluate gradients
            #if activation_function=='linear' or activation_function=='relu' or activation_function=='poisson':
            #    ll2=4.5
            #else:
            ll2=0.
                
            rbm, theta, grads = update_parameters( v0, v, meanzgivenv, l_rate, rbm, grads, epoch, batch, l2 = ll2)                
            
            #exponential decay option for the learning rate
            if str(learning_rate_option)=='exp_decay':
                if iterations > startdecay and iterations <= stopdecay:
                    eta = eta*r
                    eps_w = eta
                    eps_b = eta
                    eps_c = eta
            
            # increase batch index
            batch = batch + 1
        
        reconstruction.append( reconstruction_error(Stest, theta, activation_function))
        
        minREC = min(reconstruction[-1], minREC)
        if minREC == reconstruction[-1]:
            theta_min = theta
        """
        if epoch%plot_each==0:
            fig, ax = pl.subplots(figsize=(16,16))
            ax.plot(np.arange(1,epoch+1),reconstruction ,color='black',marker='.')
            ax.set_ylabel('reconstruction error', fontsize = 24)
            ax.set_xlabel('# epoch')
            pl.yticks(fontsize = 30)
            pl.xticks(fontsize = 30)
            pl.grid(True)
            pl.show()
		"""
		
        #reset batch index
        batch=1

        # calculate pseudo-likelihood over training and test set (evaluated on minibatches
        # because too expensive to use all train/test set)
        start=time.time()
        PSL = rbm.pseudolikelihood(S[np.random.permutation(Md)[:m],:],activation_function)
        PSL_test = rbm.pseudolikelihood(Stest[np.random.permutation(Stest.shape[0])[:m],:],activation_function)
        #print("Time PSL:", time.time()-start)
        maxPSL = max(PSL,maxPSL)
        if maxPSL == PSL:
            theta_max = theta
        PSLv[epoch-1] = PSL
        PSLv_test[epoch-1] = PSL_test
        
        #reconstruction.append(reconstruction_error(S, theta, activation_function))
        
        grads_max["DW"][:,epoch-1]=np.amax(np.absolute(grads["DW"]))
        grads_max["Db"][:,epoch-1]=np.amax(np.absolute(grads["Db"]))
        grads_max["Dc"][:,epoch-1]=np.amax(np.absolute(grads["Dc"]))
        
        #print('epoch ', epoch,' total # of iterations ', iterations,' l.rate ',eta)

        #print('PSL train ',PSL,' maxPSL ',maxPSL, ' PSL test ', PSL_test)
        #print('reconstruction error '+str(reconstruction[-1])+', '+str(np.round(100*reconstruction[-1]/Stest.shape[1], decimals=2))+'%')
        
        ################## BEGIN PLOTTING ####################
        '''
        if epoch%plot_each==0:
            fig, ax = pl.subplots(figsize=(16,16))
            ax.plot(np.arange(1,epoch+1),PSLv[:epoch],color='blue',marker='.')
            ax.set_ylabel('pseudo-likelihood', fontsize = 24)
            ax.set_xlabel('# epoch')
            pl.yticks(fontsize = 30)
            pl.xticks(fontsize = 30)
            pl.show()
            
            fig1, axs = pl.subplots(nrows=4,ncols=2,figsize=(16,16))
            #% pseudo-likelihood
            axs[0,0].plot(np.arange(1,epoch+1),PSLv[:epoch],color='blue',marker='.', label = 'train')
            axs[0,0].plot(np.arange(1,epoch+1),PSLv_test[:epoch],color='red',marker='.', label ='test')
            axs[0,0].set_ylabel('pseudo-likelihood', fontsize = 24)
            axs[0,0].set_xlabel('# epoch')
            axs[0,0].legend()
            #axs[0,0].set_xlim(1,maxepoch)
            #axs[0,0].set_ylim(-218,maxPSL)
            #axs[0,0].set_xscale('log')
            #
            if epoch%plot_each==0:
                axs[0,1].hist(z.astype(int), density=False)
            axs[0,1].set_xlabel('hidden nodes distribution', fontsize= 18)
            #
            ##% W and DW
            if epoch%plot_each==0:
                axs[1,0].hist(rbm.W.flatten(),bins=25,density=False)
            axs[1,0].set_xlabel('visible-hidden connections')
            
            axs[1,1].scatter(np.arange(maxepoch),grads_max["DW"],marker='.')
            axs[1,1].set_xlabel('# epoch')
            axs[1,1].set_ylabel('connections updates')
            axs[1,1].set_xlim(1,maxepoch)
            axs[1,1].set_xscale('log')
            axs[1,1].set_yscale('log')
            #
            ##% b and Db
            if epoch%plot_each==0:
                axs[2,0].hist(rbm.b.flatten(),density=False)
            axs[2,0].set_xlabel('visibles biases')
            #
            axs[2,1].scatter(np.arange(maxepoch),grads_max["Db"],marker='.')
            axs[2,1].set_xlabel('# epoch')
            axs[2,1].set_ylabel('visibles biases updates')
            axs[2,1].set_xlim(1,maxepoch)
            axs[2,1].set_xscale('log')
            axs[2,1].set_yscale('log')
            #
            ##% c and Dc
            if epoch%plot_each==0:
                axs[3,0].hist(rbm.c.flatten(),density=False)
            axs[3,0].set_xlabel('hidden biases')
            #
            axs[3,1].scatter(np.arange(maxepoch),grads_max["Dc"],marker='.')
            axs[3,1].set_xlabel('# epoch')
            axs[3,1].set_ylabel('hidden biases updates')
            axs[3,1].set_xlim(1,maxepoch)
            axs[3,1].set_xscale('log')
            axs[3,1].set_yscale('log')
            pl.show()
            
    #'''
        ######################### END PLOTTING ########################
        #% increase epoch index
        epoch = epoch + 1
        #print("TIME:", time.time()-start1)
            
    
    
    
    filename='grads_'+str(activation_function)+'_'+str(M)
    with open(filename+'.txt', 'wb') as f:
        pickle.dump(grads,f)
    #
    np.savetxt('./'+outdirectory+'/'+'PSLv_'+str(activation_function)+'_'+str(M)+'.txt',PSLv)
    np.savetxt('./'+outdirectory+'/'+'PSLv_test_'+str(activation_function)+'_'+str(M)+'.txt',PSLv_test)
    np.savetxt('./'+outdirectory+'/'+'z_'+str(activation_function)+'_'+str(M)+'.txt',z.astype(int))
    np.savetxt('./'+outdirectory+'/'+'W_'+str(activation_function)+'_'+str(M)+'.txt',rbm.W)
    np.savetxt('./'+outdirectory+'/'+'b_'+str(activation_function)+'_'+str(M)+'.txt',rbm.b)
    np.savetxt('./'+outdirectory+'/'+'c_'+str(activation_function)+'_'+str(M)+'.txt',rbm.c)
    
    #plot on screen and save
   # figname='train_'+str(activation_function)+'_'+str(M)
   # pl.savefig(str(figname)+'.png')
   # pl.show()
    end=time.time()
    #print("Elapsed time is",end-start0,"seconds")


    #evaluate pseudo-likelihood test set
    start=time.time()
   # print('evaluating pseudo-likelihood over the entire test set ...\n')
    PSL_entiretestset = rbm.pseudolikelihood(Stest, activation_function)
    #print('pseudo-likelihood over the entire test set = ', PSL_entiretestset)
    #print("computing PSL time:", time.time()-start)

    
    #% evaluate log-likelihood
    #% number of annealing runs
    #numruns = 100
    #e=1e-6
    #vbeta=np.concatenate((np.arange(0,(0.5+e),1/1000),np.arange(0.5,(0.9+e),1/10000),np.arange(0.9,(1.+e),1/100000)))
    #print('evaluating log-likelihood test set ...\n')
    #visualise = true;
    #[logZ, logZ_up, logZ_down, logZ_ind, log_w] = AIS(theta_max, activation_function, numruns, vbeta, S)
    
    rbm_max = RBM( Nv, M, 0., 0., 'linear', hidden_bias = False, visible_bias = False, init = False)
    rbm_min = RBM( Nv, M, 0., 0., 'linear', hidden_bias = False, visible_bias = False, init = False)
    
    rbm_max.W = theta_max["W"]
    rbm_max.b = theta_max["b"]
    rbm_max.c = theta_max["c"]
    rbm_min.W = theta_min["W"]
    rbm_min.b = theta_min["b"]
    rbm_min.c = theta_min["c"]

    _, Z, _ = rbm.compute_Z_llh(v_all, 0., 0., rbm_gt, 'rbm', tit = '')
    loglikelihood_test = rbm.log_likelihood( activation_function, np.log(Z), Stest)
    loglikelihood_train = rbm.log_likelihood( activation_function, np.log(Z), S)
    
    
    #ll_data = [PSL_entiretestset,logZ,logZ_up,logZ_down,loglikelihood_test,loglikelihood_train]
    np.savetxt('ll_data_'+str(activation_function)+'_'+str(M)+'.txt', theta_max["W"])
    
   # print('\nPerformance of maximum likelihood')
    #print('log partition function = ',logZ,' lower bound ', logZ_down,' upper bound ',logZ_up)
    #print('log partition function = ',logZ)
   # print('log-likelihood over test set = ',loglikelihood_test)
   # print('log-likelihood over training set 1=',loglikelihood_train)
    
    filename='recon_'+str(activation_function)
    with open(filename+'.txt', 'wb') as f:
        pickle.dump(reconstruction,f)
    
    filename='pseudolh_test_'+str(activation_function)
    with open(filename+'.txt', 'wb') as f:
        pickle.dump(PSLv_test,f)
    
    return rbm, rbm_max, rbm_min

def parameters_initialization(S,Nv,Nh,maxepoch, std_init):
    p = np.mean(S,axis=0)
    epsilon = 1e-12
    W = np.sqrt(0.1/Nv)*np.random.normal(0,1,size=(Nv, Nh)) # same scaling as monasson
    #W = (2 * (np.random.uniform(size=(Nv,Nh))>.5)-1)*math.sqrt(0.1/Nv)# % tubiana and monasson choice
    #W=np.repeat(np.array([[1,0,1,0,1]]),Nv,axis=0)
    c = np.array([np.dot(p,W)]) # Nik's choice to set the hidden current to almost zero
    #c  = np.zeros(Nh)
    #b = np.array([np.log(p+epsilon)-np.log(1-p-epsilon)]) # as in an independent spin model
    #b = np.log(p+epsilon)-np.log(1-p-epsilon) - np.dot(1-c-np.dot(p,W),W.T) % Nik Poisson
    b = np.zeros((1,Nv)) #b_rbm
    grads_max={"DW":np.zeros((1,maxepoch)), "Db":np.zeros((1,maxepoch)),"Dc":np.zeros((1,maxepoch))}
    rbm = RBM( Nv, Nh, 0., 0., 'linear', hidden_bias = True, visible_bias = True, init = False)
    rbm.W = W
    rbm.b = b
    rbm.c = c
    theta = {}
    theta["W"] = W
    theta["b"] = b
    theta["c"] = c
    
    grads={"DW":np.zeros((Nv,Nh)),"Db":np.zeros((1,Nv)),"Dc":np.zeros((1,Nh))}
    
    PSLv = np.zeros(maxepoch)
    PSLv_test = np.zeros(maxepoch)
    
    return rbm, theta, PSLv,PSLv_test,grads,grads_max

def update_parameters(v0,v,meanzgivenv,l_rate, rbm, grads,epoch,batch, l1=0,l2=0,fin_mom=0):
    
    W = rbm.W
    b = rbm.b
    c = rbm.c

    if epoch>5:
        mom=fin_mom
    else:
        mom=0.
                
    m=v0.shape[0]
                
    #mean based on conditional distribution
    i_v0=np.matmul(v0,W)-c
    mean_z0=meanzgivenv(i_v0)
    emp_vz = np.matmul(v0.T,mean_z0) / m
    emp_v=np.mean(v0,axis=0)
    emp_z=np.mean(mean_z0,axis=0)

                
    #mean based on joint distribution
    i_vk=np.matmul(v,W)-c
    mean_zk = meanzgivenv(i_vk)
    ens_vz = np.matmul(v.T,mean_zk) / m
    ens_v = np.mean(v,axis=0)
    ens_z = np.mean(mean_zk,axis=0)
                
    #calculating gradients
    grad_W = emp_vz - ens_vz
    grad_b = emp_v - ens_v
    grad_c = emp_z - ens_z
    eps_w = l_rate
    eps_b = l_rate
    eps_c = l_rate

    grads["DW"] = mom * grads["DW"] + eps_w * ( grad_W - l2 * W / m - l1 * np.sign(W) / m )
    grads["Db"] = mom * grads["Db"] + eps_b * grad_b
    grads["Dc"] = mom * grads["Dc"] + eps_c * ( grad_c - l2 * c / m )
    
    theta = {}
    theta["W"] = W + grads["DW"]
    theta["b"] = b + grads["Db"]
    theta["c"] = c + grads["Dc"]
    
    rbm.W = W + grads["DW"]
    rbm.b = b + grads["Db"]
    rbm.c = c + grads["Dc"]

    return rbm, theta, grads

                
