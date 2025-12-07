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
from sampling_functions import mean_zgivenv_relu
from matplotlib.ticker import MaxNLocator
from scipy.optimize import fsolve
from itertools import product
from itertools import combinations
import random
from scipy.special import binom
import pdb



import warnings
warnings.filterwarnings("ignore")

def decomp(states,k,N):
    dec_s=states>0.
    s_= np.array([int(d) for d in np.binary_repr(k+1,width=N)])
    dec_s[dec_s!=0]=s_
    return dec_s


class Lattice_Gas:
    
    def __init__(self, v, N, h, J, T, if_plot=True, tit=''):
        
        """
        Initialize the ground truth model.
        
        Args:
            v (array): units configurations
            N (int): number of units
            h (float): fields of the ground truth model.
            J (float): couplings of the ground truth model.
            T (float): three body interactions of the ground truth model.
        """
        
        self.N = v.shape[1]
        
        Ns = [h, J, T]
        s = np.sum(v, axis = 1)
        
        op_truth = np.zeros(v.shape[0])
        
        for order in range(min(N,3)):
            op_truth[np.where(s == order+1)[0]] = np.random.normal(loc = Ns[order], scale = np.absolute(Ns[order]/5), size = len(np.where(s == order+1)[0]) )
            
        self.interactions = op_truth
        
        self.hs = op_truth[np.where(np.sum(v, axis = 1)==1)]
        self.Js = op_truth[np.where(np.sum(v, axis = 1)==2)]
        self.Ts = op_truth[np.where(np.sum(v, axis = 1)==3)]
        
        print(vars(self))
        
        if if_plot:
            
            orde_2m_truth = np.zeros((N))
            orde_truth = np.zeros((N))
            
            for s in range(N):
                orde_2m_truth[s] = np.sqrt(np.mean(np.square(op_truth[np.where(np.sum(v, axis=1) == s+1)])))
                orde_truth[s] = np.mean(op_truth[np.where(np.sum(v, axis=1) == s+1)])
            
            fig, ax = pl.subplots(figsize=(16,16))
            ax.set_title(tit, pad=40, fontsize = 100)
            ax.scatter(np.sum(v, axis=1)[1:], op_truth[1:], s = 1000, label = r'$ I^{gt}_{k_1,...,k_s} $')
            ax.scatter(np.arange(1,N+1, 1), orde_truth, s = 1000, color ='red', label = r'$\overline{ I_s} $')
            #ax.scatter(np.arange(1,N+1, 1), orde_2m_truth, s = 600, color ='green', label= r'$\sqrt{\overline{ I^{(s)^{2}}} }$')
            ax.set_xlabel('s', fontsize = 100)
            ax.set_ylabel(r'$I^{gt}_{k_1,...,k_s}$', fontsize = 100)
            ax.tick_params(labelsize=80)
            ax.xaxis.set_major_locator(MaxNLocator(integer=True))
            pl.grid(True)
            pl.legend(fontsize = 80)
            ax.spines['top'].set_visible(False)
            ax.spines['right'].set_visible(False)
            pl.savefig('figures/lattice_gas.png', dpi=300, bbox_inches='tight')
            pl.show()
            
    def compute_Q(self, v):
        
        N = self.N
        
        orde_2m = np.zeros((N))
        orde = np.zeros((N))
        
        for s in range(N):
            orde_2m[s] = np.sqrt(np.mean(np.square(self.interactions[np.where(np.sum(v, axis=1) == s+1)])))
            orde[s] = np.mean(self.interactions[np.where(np.sum(v, axis=1) == s+1)])

        orde_2m = np.where(orde_2m < 1e-10, 1e-10, orde_2m)        

        Qs = np.array([ orde_2m[s+1]/orde_2m[s] for s in range(N-1)])
        Q0s = np.array([ orde[s+1]/orde[s] for s in range(N-1)])
        
        return Q0s, Qs
        
        
    def compute_Z_llh(self, v, model, ground_truth, if_plot = True, tit=''):
        
        '''
        Compute partition function and log-likelihood of the lattice gas model
        
        Parameters
        ----------
        v: visible configurations
    
        Returns
        -------
        Z_d : partition function of data distribution
        H_d : energy of the single states
        llh : log-likelihood <ln p_lg>_p_lg
        
        '''
        
        v_str = np.array([str(vi) for vi in v])
        H_m = np.zeros((v.shape[0],1))
        H_d = np.zeros((v.shape[0],1))
        
        for i, vi in enumerate(v): 
            
            Ns = int(sum(vi))
            for k in range(int(2**Ns-1)):
                S_ = np.array(decomp(vi, k, Ns),  dtype = int)
                #S_ = decomp(vi, k, Ns)
                
                if ground_truth == 'lg':
                    H_m[i] = H_m[i] - model.interactions[np.where(v_str == str(S_))[0][0]]
                else:
                    H_m[i] = H_m[i] - model.mapping(if_plot = False)[np.where(v_str == str(S_))[0][0]]
                    
                H_d[i] = H_d[i] - self.interactions[np.where(v_str == str(S_))[0][0]]
        
        Z_d = np.sum( np.exp(-H_d) )
        Z_m = np.sum( np.exp(-H_m) )
        
        #llh = np.dot(np.exp(-H_d.T), -S.T)/Z_d - np.log(Z_RBM)
        
        llh = - np.sum(H_d * np.exp(-H_m))/Z_m - np.log(Z_d)
        
        if if_plot:
            
            x = np.exp(-H_d)/Z_d
            v_str_plot = [v_s[1:-1] for v_s in v_str]
            fig, ax = pl.subplots(figsize=(8,8))
            ax.set_title(r''+tit, pad = 10, fontsize = 30)
            if ground_truth =='lg':
                ax.scatter(v_str_plot, x, s = 100, label = r' $\langle \ln \; p_{lg} \rangle_{lg}=$'+str(np.round(llh, decimals=3)))
            else:
                ax.scatter(v_str_plot, x, s = 100, label = r' $\langle \ln \; p_{RBM} \rangle_{lg}=$'+str(np.round(llh, decimals=3)))
            ax.set_xlabel('state', fontsize = 30)
            ax.set_ylabel('state probability', fontsize = 30)
            ax.tick_params(labelsize=20)
            #pl.grid(True)
            pl.legend(fontsize = 25)
            #pl.yscale('log')
            pl.savefig('figures/lg_probabilities.png', dpi=300, bbox_inches='tight')
            pl.show()
            
        
        return H_d, Z_d, llh
    
    
    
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
        
        #print(vars(self))
        
        
    def perturb_ic(self, standard_initialization, rbm_gt, activation_function, hidden_bias=True, visible_bias = False, noise=0.):
        """
        Perturb the ground truth model with gaussian noise and set it as initial conditions for training.
        
        Args:
            rbm_gt (class): ground truth rbm.
            activation_function (str): activation function of the hidden nodes
            hidden_bias (bool): define c as the hidden biases. If False, hidden biases are set to 0 and excluded from training.
            noise (float): standard deviation of the gaussian noise added to the ground truth initialization.
        
        """
        
        self.N = rbm_gt.W.shape[0]
        self.M = rbm_gt.W.shape[1]
        
        self.W = rbm_gt.W + np.random.normal(0, noise, size = rbm_gt.W.shape)
        self.b = rbm_gt.b + np.random.normal(0, noise, size = rbm_gt.b.shape)
        self.c = rbm_gt.c + np.random.normal(0, noise, size = rbm_gt.c.shape)
        
        if not hidden_bias:
            self.c = np.zeros((1,self.M))
        if not visible_bias:
            self.b = np.zeros((1,self.N))
            
        self.activation_function = activation_function
        
        if standard_initialization:
            std = 0.01
            
            # Initialize weights and biases
            self.W = np.random.normal(0., std, size=(self.N,self.M))
            self.b = np.random.normal(0, std, size=(1,self.N))
            self.c = np.random.normal(0, std, size=(1,self.M))
            
            if not hidden_bias:
                self.c = np.zeros((1,self.M))
            if not visible_bias:
                self.b = np.zeros((1,self.N))
            
            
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
        elif (str(activation_function)=='relu'):
            #K = lambda x,c: cumulant_relu(x,c)
            K = lambda x,c: np.square(x)/2. - np.multiply(x,c) + np.log((1+erf((x-c)/math.sqrt(2)))/(1-erf(c/math.sqrt(2))))
        elif (str(activation_function)=='step'):
            K = lambda x,c: np.log(1.+np.exp(np.subtract(x,c)))-np.log(1+np.exp(-c))
        elif (str(activation_function)=='exponential'):
            K = lambda x,c: np.multiply(np.exp(-c),(np.exp(x)-1))
        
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
    
    def compute_moments(self, W0, g, s_max, if_plot =False, all_vars = False):
    
        '''
        Implementation of expanded interaction moments.
    
        Parameters
        ----------
        N : number of visible nodes
        
        M : number of hidden nodes
        
        W0 : weight mean
        
        g : absolute standard deviation
        
        c: hidden biases
        
        activation : hidden nodes activation function
        
        s_max : order of interaction to display
    
        Returns
        -------
        First and second interaction moment
    
        '''
        
        M = self.M
        activation = self.activation_function
        b_mean = np.mean(self.b)
        if self.c.all() == np.zeros((1,M)).all():
            c = self.c[0,0]
        else:
            c = self.c
        
        
        if (str(activation)=='linear'):
            K = lambda x,c: np.square(x)/2 -np.multiply(x,c)
            K1 = lambda x: x
            K2 = lambda x: x*0+1
        elif (str(activation)=='relu'):
            K = lambda x,c: np.square(x)/2. - np.multiply(x,c) + np.log((1+erf((x-c)/math.sqrt(2)))/(1-erf(c/math.sqrt(2))))
            K1 = lambda x: x + math.sqrt(2/math.pi) * np.true_divide(np.exp(-x**2/2),(1+erf(x/math.sqrt(2))))
            K2 = lambda x: 1 - np.multiply((K1(x)-x), K1(x))
        elif (str(activation)=='step'):
            K = lambda x,c: np.log(1.+np.exp(np.subtract(x,c)))-np.log(1+np.exp(-c))
            K1 = lambda x: math.exp(x)/(1+math.exp(x))
            K2 = lambda x: math.exp(x)/(1+math.exp(x))**2
        elif (str(activation)=='exponential'):
            K = lambda x,c: np.multiply(np.exp(-c),(np.exp(x)-1))
            K1 = lambda x: math.exp(x)
            K2 = lambda x: math.exp(x)
           
        #eq. 13,14,15
        alpha = np.array([ np.sum([ (-1)**p * binom(s,s-p) * K1((s+1-p)*W0) for p in range(s+1)]) for s in range(s_max)])
        beta = np.array([ np.sum([ (-1)**p / 2 * binom(s,s-p) * K2((s+1-p) * W0) for p in range(s+1)]) for s in range(s_max)])
        gamma = np.array([ np.sum([ (-1)**p * binom(s-1,s-1-p) * K2((s+1-p) * W0) for p in range(s+1)]) for s in range(s_max)])
        gamma[0] = 0.
        
        if if_plot:
            fig = pl.figure(figsize=(16,16))
            #pl.suptitle(r'Square root of $s$-th order interaction $2^{nd}$ moment for '+str(activation_function)+' activation', fontsize = 28)
            ax = fig.subplots() 
            pl.title(r'$\alpha^*$',fontsize=60)
            #pl.yscale('log')
            pl.yticks(fontsize = 50)
            pl.xticks(fontsize = 50)
            ax.spines['top'].set_visible(False)
            ax.spines['right'].set_visible(False)
            pl.ylabel(r'$\alpha^*$',fontsize=60)
            pl.xlabel(r'$s$',fontsize=60)
            for esse in range(1,s_max):
                ax.scatter(np.arange(0,s_max,1),alpha, lw = 6)
            pl.show()
            
            fig = pl.figure(figsize=(16,16))
            #pl.suptitle(r'Square root of $s$-th order interaction $2^{nd}$ moment for '+str(activation_function)+' activation', fontsize = 28)
            ax = fig.subplots() 
            pl.title(r'$\beta^*$',fontsize=60)
            #pl.yscale('log')
            pl.yticks(fontsize = 50)
            pl.xticks(fontsize = 50)
            ax.spines['top'].set_visible(False)
            ax.spines['right'].set_visible(False)
            pl.ylabel(r'$\beta^*$',fontsize=60)
            pl.xlabel(r'$s$',fontsize=60)
            for esse in range(1,s_max):
                ax.scatter(np.arange(0,s_max,1),beta, lw = 6)
            pl.show()
        
        #eq. 10
        I0_s = M * np.array([ np.sum([ (-1)**p * binom(s+1,s+1-p) * K((s+1-p) * W0, c) for p in range(s+1)]) for s in range(s_max)])
        #eq. 17,18
        mom1 = np.array([ g**2 * beta[s] *(s+1) for s in range(s_max)])
        mom2 = np.array([ (s+1)*g**2 * alpha[s]**2 + (s+1)*g**4/M * (beta[s]**2 * ((s+1)*M+2) + s/2*gamma[s]**2)  for s in range(s_max)])
        
        I0_s[0] = I0_s[0] + b_mean
        
        if str(activation) == 'exponential':
            mom1 = M * np.array( [ (np.exp( W0 + g**2/(2*M))-1)**(s+1) for s in range(s_max)] )
            
            mom1[0] = mom1[0] + b_mean
            
            g1 = np.exp( W0 + g**2 / (2*M) ) - 1 
            g2 = np.exp( 2*(W0 + g**2 / M) ) - 2 * g1 - 1
            
            mom2 =  np.array([ M * g2**(s+1) + M*(M-1)*g1**(2*(s+1))  for s in range(s_max)])
            
            B0 = 1-b_mean/M
            g01 = np.exp( W0 + g**2 / (2*M) ) - B0
            g02 = np.exp( 2*(W0 + g**2 / M) ) - 2 * B0 * g01 - B0**2
            
            mom2[0] = M * g02 + M*(M-1) * g01**2
            
            I0_s = 0.
        
        if all_vars:
            return mom1 + I0_s, mom2 + np.square(I0_s) + 2*I0_s*mom1, alpha, beta, gamma
        else:
            return mom1 + I0_s, mom2 + np.square(I0_s) + 2*I0_s*mom1
        
        
    def mapping(self, if_plot=False, I_s = True, I_s2_bar = True, tit=''):
        
        '''
        Implementation of exact mapping (eq. 3.1) from https://doi.org/10.1162/neco_a_01420

        Returns
        -------
        op : interactions of the mapped rbm

        '''
        
        N = self.N
        M = self.M
        
        W = self.W
        b = self.b
        c = self.c
        
        activation_function = self.activation_function


        if (str(activation_function)=='linear'):
            K = lambda x,c: np.square(x)/2 -np.multiply(x,c)
        elif (str(activation_function)=='relu'):
            K = lambda x,c: np.square(x)/2. - np.multiply(x,c) + np.log(1+erf((x-c)/math.sqrt(2)))
            #K = lambda x,c: cumulant_relu(x,c)
        elif (str(activation_function)=='step'):
            K = lambda x,c: np.log(1.+np.exp(np.subtract(x,c)))-np.log(1.+np.exp(-c))
        elif (str(activation_function)=='exponential'):
            K = lambda x,c: np.multiply(np.exp(-c),(np.exp(x)-1))
            
        #Implementing eq.13, 14
        op = np.zeros(2**N)
        Sop = np.zeros((2**N,N),dtype=int)

        for i in range(1,2**N):
            Sop[i,:]=np.array([bool(int(d)) for d in np.binary_repr(int(i),width=N)])
            Ns = int(sum(Sop[i,:]))
        
            for k in range(int(2**Ns-1)):
                #find primitive states from state Sop
                
                S_=decomp(Sop[i,:],k, Ns)
                
                #compute interaction term from RBM architecture for every state
                op[i] = op[i] + np.sum(K(np.sum(W[S_,:],axis=0).reshape(1,M),c))*(-1)**(Ns-sum(S_))
            
            if Ns==1:
                op[i] = op[i] + b[:,S_]
        
        if if_plot:
            w0 = np.mean(W)
            g = np.std(W)*np.sqrt(M)
            
            orde = [np.mean(op[np.where(np.sum(Sop, axis=1) == s+1)]) for s in range(N)]
            
            I_avg, I_mom2 = self.compute_moments(w0, g, N)
            
            
            fig, ax = pl.subplots(figsize=(16,16))
            ax.set_title(tit, pad=40, fontsize = 100)
            ax.scatter(np.sum(Sop, axis=1)[1:], op[1:], s = 1000, label=r'$I_{k_1,...,k_s}$')
            #ax.errorbar(np.ones((N)), I_avg[0] + b[0,:], yerr = I_mom2[0]-I_avg[0]**2, marker = 'h', capsize= 3, markersize = 6, ls ='', color='darkorange')
            #ax.errorbar(np.arange(2,N+1,1), I_avg[1:], yerr = I_mom2[1:]-I_avg[1:]**2, marker = 'h', capsize= 3, markersize = 6, ls ='', color='darkorange', label = r'$I_s$')
            if I_s:
                ax.scatter(np.ones((N)), I_avg[0] + b[0,:]-np.mean(b), marker = 'h', s = 800, ls ='', color='darkorange')
                ax.scatter(np.arange(2,N+1,1), I_avg[1:], marker = 'h', s = 800, ls ='', color='darkorange', label = r'$I_s$')
                ax.scatter(np.arange(1,N+1, 1), orde, s = 800, color ='red', label = r'$\overline{ I_s} $')
            ax.set_xlabel('s', fontsize = 150)
            ax.set_ylabel(r'$I_{k_1,...,k_s}$', fontsize = 150)
            ax.tick_params(labelsize=110)
            pl.grid(True)
            if activation_function=='relu':
                pl.legend(fontsize= 80)
            ax.spines['top'].set_visible(False)
            ax.spines['right'].set_visible(False)
            pl.savefig('figures/'+tit+'_'+str(activation_function)+'.png', dpi=300, bbox_inches='tight')
            pl.show()
            
            if I_s2_bar:
                fig, ax = pl.subplots(figsize=(16,16))
                ax.set_title(tit, pad=40, fontsize = 100)
                ax.scatter(np.sum(Sop, axis=1)[1:], op[1:]**2, s = 1000, label=r'${I_{k_1,...,k_s}}^2$')
                #ax.errorbar(np.ones((N)), I_avg[0] + b[0,:], yerr = I_mom2[0]-I_avg[0]**2, marker = 'h', capsize= 3, markersize = 6, ls ='', color='darkorange')
                #ax.errorbar(np.arange(2,N+1,1), I_avg[1:], yerr = I_mom2[1:]-I_avg[1:]**2, marker = 'h', capsize= 3, markersize = 6, ls ='', color='darkorange', label = r'$I_s$')
                s = np.sum(Sop, axis = 1)
                I_mom2_emp = [ np.mean(op[np.where(s == order+1)[0]]**2) for order in range(N)]
                ax.scatter(np.arange(2,N+1,1), I_mom2_emp[1:], marker = 'h', s = 800, ls ='', color='purple', label = r'$\overline{I_s^2}$')
                ax.scatter(np.arange(2,N+1,1), I_mom2[1:], marker = 'h', s = 800, ls ='', color='orange', label = r'$I_{s,2}$')
                ax.set_xlabel('s', fontsize = 150)
                ax.set_ylabel(r'${I_{k_1,...,k_s}}^2$', fontsize = 150)
                ax.tick_params(labelsize=110)
                pl.grid(True)
                if activation_function=='relu':
                    pl.legend(fontsize= 80)
                ax.spines['top'].set_visible(False)
                ax.spines['right'].set_visible(False)
                pl.savefig('figures/'+tit+'_2mom_'+str(activation_function)+'.png', dpi=300, bbox_inches='tight')
                pl.show()
            
            s = np.sum(Sop, axis = 1)
            fig, ax = pl.subplots(figsize=(8,8))
            ax.set_title('Interactions distribution', pad=10, fontsize = 30)
            for order in range(N):
                ax.hist(op[np.where(s == order+1)[0]], bins = int(2*N /(order+1)), label = 's='+str(order+1), alpha = 0.5)
            ax.set_xlabel(r'$I_{k_1,...,k_s}$', fontsize = 30)
            ax.tick_params(labelsize=25)
            pl.grid(True)
            pl.legend(fontsize = 25 )
            #pl.savefig('figures/'+tit+'.png', dpi=300, bbox_inches='tight')
            pl.show()
            
        #return Sop, op        
        return op
        
    
    
    def exact_train(self, maxepoch, v, l_rate, H_d, Z_d, rbm_gt, lg, ground_truth, hidden_bias=True, visible_bias=True, if_plot = False):
        
        '''
        Train rbm with exact maximization of the log-likelihood with respect to a lattice gas distribution or a generative rbm distribution
        
        Args
            maxepoch (int) : maximum number of training steps.
            v (array) : visible configurations
            l_rate (float) : learning rate
            H_d (array) : energy of the single states for the lattice gas model
            Z_d (float) : partition function of the lattice gas model
            rbm_gt (class) : ground truth rbm
            ground_truth (str): can be set to 'lg' for lattice gas and 'rbm' for generative rbm
            hidden_bias (bool): if False, hidden biases are set to 0 and excluded from training.
            
        '''
        
        colors = []
        for i in range(v.shape[1]):
            colors.append( 'C'+str(i))
            
        lh = []
        grads = {}
        epoch = 0
        
        activation_function = self.activation_function
        
        llh_gt = - np.sum(H_d * np.exp(-H_d))/Z_d - np.log(Z_d)
            
        if (str(activation_function)=='linear'):
            K = lambda x,c: np.square(x)/2 -np.multiply(x,c)
            K1 = lambda x: x
            K2 = lambda x: x*0+1
        elif (str(activation_function)=='relu'):
            #K = lambda x,c: cumulant_relu(x,c)
            K = lambda x,c: np.square(x)/2. - np.multiply(x,c) + np.log((1+erf((x-c)/math.sqrt(2)))/(1-erf(c/math.sqrt(2))))
            K1 = lambda x: x + math.sqrt(2/math.pi) * np.true_divide(np.exp(-x**2/2),(1+erf(x/math.sqrt(2))))
            K1 = lambda x: mean_zgivenv_relu(x)
            K2 = lambda x: 1 - np.multiply((K1(x)-x), K1(x))
        elif (str(activation_function)=='step'):
            K = lambda x,c: np.log(1.+np.exp(np.subtract(x,c)))-np.log(1+np.exp(-c))
            K1 = lambda x: np.exp(x)/(1+np.exp(x))
            K2 = lambda x: np.exp(x)/np.square(1+np.exp(x))
        elif (str(activation_function)=='exponential'):
            K = lambda x,c: np.multiply(np.exp(-c),(np.exp(x)-1))
            K1 = lambda x: np.exp(x)
            K2 = lambda x: np.exp(x)
        
        if if_plot:
            pl.ion()
            fig1, axs = pl.subplots(nrows=3,ncols=2,figsize=(24,24))
            fig1.subplots_adjust(wspace=0.45, hspace=0.4)
            
        while epoch <= maxepoch:

            W = self.W
            b = self.b
            c = self.c
            
            #compute positive term of the log-likelihood gradient
            bv = np.dot(b, v.T)
            
            i_v = np.dot(v, W) - c
            
            z = K1(i_v)
            
            if ground_truth == 'lg':
                
                pos_c = np.dot(np.exp(-H_d.T), z) / Z_d
                #print('pos_c', pos_c)
                
                pos_b = np.dot(np.exp(-H_d.T), v) / Z_d
                
                arg = v * np.array([np.sum(K1(i_v).T, axis=0)]).T
                
                pos_W = np.dot( np.exp(-H_d.T), arg).T /Z_d
                
            elif ground_truth == 'rbm' or ground_truth == 'rbm_3body':
                
                W_gt = rbm_gt.W
                b_gt = rbm_gt.b
                c_gt = rbm_gt.c
                
                bv_gt = np.dot(b_gt, v.T)
                
                i_v_gt = np.dot(v, W_gt)-c_gt
                
                z_gt = K1(i_v_gt)
                
                S_gt, Z_gt, llh_gt = rbm_gt.compute_Z_llh(v, H_d, Z_d, rbm_gt, ground_truth, if_plot = False)
                
                pos_c = np.dot(np.exp(-S_gt), z_gt) / Z_gt
                #print('pos_c', pos_c)
                
                pos_b = np.dot(np.exp(-S_gt), v) / Z_gt
                
                arg = v * np.array([np.sum(K1(i_v).T, axis=0)]).T
                
                pos_W = np.dot( np.exp(-S_gt), arg).T /Z_gt
            
            #partition function and negative term of log-likelihood gradient
            S = - bv - np.sum(K(i_v, c).T, axis = 0)
            Z = np.sum(np.exp(-S))
            
            neg_b = np.dot(np.exp(-S), v) / Z
            
            neg_c = np.dot(np.exp(-S), z) / Z
            #print('neg_c',neg_c)
            
            neg_W = np.dot( np.exp(-S), arg).T / Z
            
            #compute gradients
            grad_W = pos_W - neg_W
            grad_b = pos_b - neg_b
            grad_c = pos_c - neg_c
            
            if not hidden_bias:
                grad_c = grad_c*0.
            if not visible_bias:
                grad_b = grad_b*0.
            
            
            #print('grad_W', grad_W)
            #print('grad_b', grad_b)
            #print('grad_c', grad_c)
            
            #set the number of recorded steps based on length of training
            if (epoch % 10 +1):
                
                inter = self.mapping(if_plot=False)
                inter_s = [inter[np.where(np.sum(v, axis=1) == s+1)] for s in range(v.shape[1])]
                
                _, Z_RBM, llh_scat = self.compute_Z_llh(v, H_d, Z_d, rbm_gt, ground_truth, if_plot =False)
                
                lh.append(llh_scat)
                
                if if_plot:
                    
                    #plot the parameters evolution during training for each training epoch
                    #axis0.scatter(np.sum(Sop,axis=1),op)
                    #axs[0,0].set_title('parameters update', fontsize =40)
                    #axs[0,1].set_title('parameters update', fontsize =40)
                    axs[0,0].scatter(np.zeros((b.shape)).flatten()+epoch, b.flatten(), s=10, color = 'black')
                    #axs[0,0].scatter(np.zeros((b.shape)).flatten()+epoch, np.sum(K(W,0.),axis=1).flatten(), s=10, color = 'red')
                    
                    axs[1,0].scatter(np.zeros((W.shape)).flatten()+epoch, W.flatten(), s=10, color = 'blue')
                    
# =============================================================================
#                     axs[2,0].scatter(np.zeros((c.shape))+epoch, c.flatten(), s=20, color = 'red')
#                     axs[2,0].set_ylabel('c', fontsize = 36)
#                     axs[2,0].tick_params(labelsize=32)
# =============================================================================
                    axs[2,1].scatter(epoch, llh_scat, s=15, color = 'lime')
                    if epoch == maxepoch:
                        axs[2,1].plot([], [], ls ='', label = r'$\frac{\langle \ln \; p_{RBM} \rangle_{gt}}{\langle \ln \; p_{gt} \rangle_{gt}} -1$='+str(np.absolute(np.round((llh_scat-llh_gt)/llh_gt,decimals=3))))
                    
                    axs[0,1].scatter(np.zeros((grad_b.shape)).flatten()+epoch, grad_b.flatten(), s=10, color = 'black')
                    axs[1,1].scatter(np.zeros((grad_W.shape)).flatten()+epoch, grad_W.flatten(), s=10, color = 'blue')
                    
                    
# =============================================================================
#                     axs[2,1].scatter(np.zeros((grad_c.shape))+epoch, grad_c.flatten(), s=20, color = 'red')
#                     axs[2,1].set_ylabel('grad c', fontsize = 36)
#                     axs[2,1].tick_params(labelsize=32)
#                     axs[2,1].hlines(0., 0,maxepoch, ls ='dashed', lw=3, color = 'black')
# ============================================================================
# =============================================================================
#                     axs[3,1].scatter(epoch, (llh_scat-llh_gt)/llh_gt, s=10, color = 'lime')
#                     axs[3,1].set_ylabel(r'$\frac{\langle \ln \; p_{RBM} \rangle_{gt}}{\langle \ln \; p_{gt} \rangle_{gt}} -1$', fontsize = 36)
#                     #axs[2,1].hlines(0., epoch, maxepoch, ls ='dashed', color = 'black')
#                     #axs[2,1].set_ylabel('log-likelihood', fontsize = 36)
#                     axs[3,1].tick_params(labelsize=32)
#                     axs[3,1].set_xlabel('epoch', fontsize = 36)
#                     axs[3,1].hlines(0., 0,maxepoch, ls ='dashed', lw=3, color = 'black')
# =============================================================================
# =============================================================================
#                     axs[2,0].scatter(np.zeros((grad_W.shape)).flatten()+epoch, grad_W.flatten(), s=10, color = 'blue')
#                     axs[2,0].set_ylabel(r'$\Delta w_{i\mu}/\eta$', fontsize = 36)
#                     axs[2,0].tick_params(labelsize=32)
#                     axs[2,0].hlines(0., 0,maxepoch, ls ='dashed', lw=3, color = 'black')
# =============================================================================
                    
                    for s in range(v.shape[1]):
                        if epoch ==0:
                            axs[2,0].scatter(np.zeros((inter_s[s].shape)).flatten()+epoch, inter_s[s].flatten(), s=5, color = colors[s])#, label = 's='+str(s+1))
                            axs[2,0].plot([], [], color = colors[s], lw =3, label = 's='+str(s+1))
                        else:
                            axs[2,0].scatter(np.zeros((inter_s[s].shape)).flatten()+epoch, inter_s[s].flatten(), s=10, color = colors[s])
                    #axs[2,0].hlines(0., 0,maxepoch, ls ='dashed', lw=3, color = 'black')
# =============================================================================
#                     axs[3,1].scatter(epoch, Z_RBM, s=20, color = 'lime')
#                     axs[3,1].set_ylabel('Z RBM', fontsize = 36)
#                     axs[3,1].tick_params(labelsize=32)
#                     axs[3,1].set_xlabel('epoch', fontsize = 36)
#                     axs[3,1].set_yscale('log')
# =============================================================================
                    pl.ioff()
                
            grads["DW"] = l_rate * grad_W
            grads["Db"] = l_rate * grad_b
            grads["Dc"] = l_rate * grad_c
            
            self.W = W + grads["DW"]
            self.b = b + grads["Db"]
            self.c = c + grads["Dc"]
                
            epoch += 1
            
        if ground_truth == 'lg':
            inter_gt = lg.interactions
            inter_s_gt = [inter_gt[np.where(np.sum(v, axis=1) == s+1)] for s in range(v.shape[1])]
            
        elif ground_truth == 'rbm' or ground_truth == 'rbm_3body':
            inter_gt = rbm_gt.mapping(if_plot=False)
            inter_s_gt = [inter_gt[np.where(np.sum(v, axis=1) == s+1)] for s in range(v.shape[1])]
        
        axs[1,0].set_ylabel(r'$w_{i\mu}$', fontsize = 60)
        axs[1,0].tick_params(labelsize=50)
        axs[0,0].set_ylabel(r'$b_i$', fontsize = 60)
        axs[0,0].tick_params(labelsize=50)
        axs[2,1].set_ylabel(r'$\langle \ln \; p_{RBM} \rangle_{gt}$', fontsize = 60)
        axs[2,1].tick_params(labelsize=50)
        axs[0,1].set_ylabel(r'$\Delta  b_i /\eta$', fontsize = 60)
        axs[0,1].tick_params(labelsize=50)
        axs[1,1].set_ylabel(r'$\Delta w_{i\mu}/\eta$', fontsize = 60)
        axs[1,1].tick_params(labelsize=50)
        axs[2,0].set_ylabel(r'$I_{k_1,...,k_s}$', fontsize = 60)
        axs[2,0].tick_params(labelsize=50)
        axs[2,1].set_xlabel('epoch', fontsize = 60)
        axs[2,0].set_xlabel('epoch', fontsize = 60)
        for s in range(v.shape[1]):
            axs[2,0].hlines(inter_s_gt[s], 0,maxepoch, ls ='dashed', lw=2, color = colors[s])
        axs[2,0].hlines(0., 0, 0., ls ='dashed', lw=2, color = 'black', label=r'$I_{k_1,...,k_s}^{gt}$')
        axs[1,1].hlines(0., 0,maxepoch, ls ='dashed', lw=4, color = 'black')
        axs[0,1].hlines(0., 0, maxepoch, ls ='dashed', lw=4, color = 'black')
    
        axs[2,1].set_title(activation_function.capitalize(), pad = 20, fontsize = 70)
        if activation_function=='relu':
            axs[2,0].legend(loc = 'center right', fontsize = 35)
            axs[2,1].set_title('ReLU', pad = 20, fontsize = 70)
            axs[2,1].hlines(llh_gt, 0, maxepoch, ls ='dashed', lw =4, color = 'black', label = r'$\langle \ln p_{gt} \rangle_{gt} $')
        axs[2,1].hlines(llh_gt, 0, maxepoch, ls ='dashed', lw =4, color = 'black')
        axs[2,1].legend(loc = 'lower right', fontsize = 35)
        pl.savefig('figures/training_'+str(activation_function)+'.png', dpi=300, bbox_inches='tight')
        pl.show()
        
    def compute_Q(self, op, v):
        
        N = v.shape[1]
        
        orde_2m = np.zeros((N))
        orde = np.zeros((N))
        
        for s in range(N):
            orde_2m[s] = np.sqrt(np.mean(np.square(op[np.where(np.sum(v, axis=1) == s+1)])))
            orde[s] = np.mean(op[np.where(np.sum(v, axis=1) == s+1)])
        
        orde_2m = np.where(orde_2m < 1e-10, 1e-10, orde_2m)
        
        Qs = np.array([ orde_2m[s+1]/orde_2m[s] for s in range(N-1)])
        Q0s = np.array([ orde[s+1]/orde[s] for s in range(N-1)])
        
        return Q0s, Qs
    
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
    

def K_act(activation_function):
    if (str(activation_function)=='linear'):
        K = lambda x,c: np.square(x)/2 -np.multiply(x,c)
    elif (str(activation_function)=='relu'):
        K = lambda x,c: np.square(x)/2. - np.multiply(x,c) + np.log((1+erf((x-c)/math.sqrt(2)))/(1-erf(c/math.sqrt(2))))
    elif (str(activation_function)=='step'):
        K = lambda x,c: np.log(1.+np.exp(np.subtract(x,c)))-np.log(1+np.exp(-c))
    elif (str(activation_function)=='exponential'):
        K = lambda x,c: np.multiply(np.exp(-c),(np.exp(x)-1))
    return K

def smart_init(vars, v, s_body, M, data_freq, activation):
    
    if (str(activation)=='linear'):
        K = lambda x,c: np.square(x)/2 -np.multiply(x,c)
        K1 = lambda x: x
        K2 = lambda x: x*0+1
    elif (str(activation)=='relu'):
        K = lambda x,c: np.square(x)/2. - np.multiply(x,c) + np.log((1+erf((x-c)/math.sqrt(2)))/(1-erf(c/math.sqrt(2))))
        K1 = lambda x: x + math.sqrt(2/math.pi) * np.true_divide(np.exp(-x**2/2),(1+erf(x/math.sqrt(2))))
        K2 = lambda x: 1 - np.multiply((K1(x)-x), K1(x))
    elif (str(activation)=='step'):
        K = lambda x,c: np.log(1.+np.exp(np.subtract(x,c)))-np.log(1+np.exp(-c))
        K1 = lambda x: math.exp(x)/(1+math.exp(x))
        K2 = lambda x: math.exp(x)/(1+math.exp(x))**2
    elif (str(activation)=='exponential'):
        K = lambda x,c: np.multiply(np.exp(-c),(np.exp(x)-1))
        K1 = lambda x: math.exp(x)
        K2 = lambda x: math.exp(x)
    
    W0, g, b_mean = vars  
    
    b_Z = np.zeros((1, v.shape[1]))+ b_mean
    W = np.zeros((v.shape[1], M)) + W0
    
    bv_Z = np.dot(b_Z, v.T)
    i_v = np.dot(v, W)
    S = - bv_Z - np.sum(K(i_v, 0.).T, axis = 0)

    Z = np.sum(np.exp(-S))
    #W0 = vars 
    #pdb.set_trace()
    eq1 = M * K(W0, 0.) + g**2/2 * K2(W0) + b_mean - np.mean(np.log(data_freq[s_body[1]])) -np.log(Z) #+ np.log(data_freq[s_body[0]])[0] 
    eq2 = M * K(2*W0, 0.) + g**2 * K2(2*W0) + 2*b_mean - np.mean(np.log(data_freq[s_body[2]])) -np.log(Z) #+ np.log(data_freq[s_body[0]])[0] 
    eq3 = M * K(3*W0, 0.) + 3*g**2/2 * K2(3*W0) + 3*b_mean - np.mean(np.log(data_freq[s_body[3]])) -np.log(Z) #+ np.log(data_freq[s_body[0]])[0] 
    #print(eq1, eq2, eq3)
    
    return [eq1, eq2, eq3]
   

def three_body(vars, rbm, activation, pos, h, J, T, W_rand):
    
    if (str(activation)=='linear'):
        K = lambda x,c: np.square(x)/2 -np.multiply(x,c)
    elif (str(activation)=='relu'):
        K = lambda x,c: np.square(x)/2. - np.multiply(x,c) + np.log((1+erf((x-c)/math.sqrt(2)))/(1-erf(c/math.sqrt(2))))
    elif (str(activation)=='step'):
        K = lambda x,c: np.log(1.+np.exp(np.subtract(x,c)))-np.log(1+np.exp(-c))
    elif (str(activation)=='exponential'):
        K = lambda x,c: np.multiply(np.exp(-c),(np.exp(x)-1))
    
    N = rbm.N
    W = W_rand.copy()
    
    x, y, z, t = vars 

    for (i, j), new_val in zip(pos, [x,y,z,t]):
        W[i][j] = new_val
    
    n_plets = [np.array([np.sum(K(np.sum(W[ind,:], axis=0), 0)) for ind in list(combinations(np.arange(N, dtype=int), n))]) for n in range(N+1)]
    
    eq1 = n_plets[2][0] - n_plets[1][0] - n_plets[1][1] - J
    eq2 = n_plets[2][1] - n_plets[1][0] - n_plets[1][2] - J
    eq3 = n_plets[2][2] - n_plets[1][1] - n_plets[1][2] - J
    eq4 = n_plets[3][0] - np.sum(n_plets[2]) + np.sum(n_plets[1]) - T
    
    return [eq1, eq2, eq3, eq4]
    
def ground_truth_training(std_init, ground_truth, gt_mean, gt_std, h, J, T, noises, N, M, l_rate, maxepoch, activation_functions, cc, bb):
    
    rbm = {}
    plots = False
    ic = False
    
    exp_val = True
    
    v = np.zeros((2**N, N), dtype =int)
    for i in range(2**N):
        v[i] = np.array([int(d) for d in np.binary_repr(int(i),width=N)], dtype =int).reshape(1,N)
    
    if ground_truth == 'lg':
        plots = True
        ic = True
    
    lg = Lattice_Gas(v, N, h, J, T, tit = 'Lattice gas model', if_plot = plots) 
    
    Q0s_gt, Qs_gt = lg.compute_Q(v)
    H_d, Z_d, llh_lg = lg.compute_Z_llh( v, lg, 'lg', tit = 'State probabilities', if_plot = plots)
    
    for activation in activation_functions:
        
        #define an RBM
        rbm[activation] = RBM( N, M, 0., gt_std, activation, hidden_bias = cc, visible_bias = bb, init = True)
        rbm_gt = RBM( N, M, gt_mean, gt_std, activation, hidden_bias = cc, visible_bias = bb, init = ic)
        
        #define generative model (random rbm or lattice gas) and compute Z and max llh 
        if ground_truth == 'rbm':
            S_gt, Z_gt, llh_gt = rbm_gt.compute_Z_llh(v, H_d, Z_d, rbm_gt, ground_truth, tit = 'ground truth RBM')
            
            Q0s_gt, Qs_gt = rbm_gt.compute_Q(rbm_gt.mapping(tit='Ground truth RBM mapping'), v)
        
        if ground_truth == 'rbm_3body':
            
            exp_val = False
            if N != 3:
                raise ValueError("Condition not met: N and M must be 3 and 4!")
                
            solution = [1,2,3,4]
            T_map = 0.
            
            while T_map != T:
                
                while solution[2]!=1:
                    
                    W = np.random.normal(0., 3., size = (N,M))
                    initial_guess = np.random.normal(0.,1e-1, size=(4))
                    
                    pos = random.sample(list(product(np.arange(N,dtype=int), np.arange(M,dtype=int))), 4)
                    # Solve
                    solution = fsolve(three_body, initial_guess, args = (rbm_gt, activation, pos, h, J, T, W), full_output=True)
                    
                rbm_gt = RBM( N, M, 0., 0.,  activation, hidden_bias = False, visible_bias = False, init = False)
                
                for i,p in enumerate(pos):
                    W[p] = solution[0][i]
                    
                rbm_gt.W = W
            
                K = K_act(activation)
                
                rbm_gt.b = np.array([[-np.sum(K(W[i,:],0.)) for i in range(N)]])
            
                T_map = np.round(rbm_gt.mapping( if_plot = False)[-1], decimals = 1)
                
            print(rbm_gt.W)
            print(rbm_gt.b)
            
            
            S_gt, Z_gt, llh_gt = rbm_gt.compute_Z_llh(v, H_d, Z_d, rbm_gt, ground_truth, if_plot = False)
            
            Q0s_gt, Qs_gt = rbm_gt.compute_Q(rbm_gt.mapping(I_s =False, tit='Ground truth RBM mapping'), v)
            
            
        
        for noise in noises:
            
            #initialize and compute Z and llh for initial rbm
            rbm[activation].perturb_ic(std_init, rbm_gt, activation, hidden_bias = cc, visible_bias = bb, noise = noise)
            
            _, Z_init, llh_init = rbm[activation].compute_Z_llh(v, H_d, Z_d, rbm_gt, ground_truth, tit = 'Probabilities comparison:\n initialized RBM vs ground truth')
        
            #compute interaction model of the initial RBM
            
            rbm[activation].mapping(I_s = exp_val, tit = 'Mapped initialized RBM')
            
            
            #train RBM with exact log-likelihood maximization (cross-entropy min)
            rbm[activation].exact_train( maxepoch, v, l_rate, H_d, Z_d, rbm_gt, lg, ground_truth, hidden_bias = cc, visible_bias = bb)
            #map the trained RBM
            I = rbm[activation].mapping(I_s = exp_val, tit = 'Trained RBM mapping')
            _, Z_final, llh_final = rbm[activation].compute_Z_llh(v, H_d, Z_d, rbm_gt, ground_truth, tit = 'Probabilities comparison: trained vs data')
            
            Q0s_final, Qs_final = rbm[activation].compute_Q(I,v)
            
            I_avg, I_mom2 = rbm[activation].compute_moments(np.mean(rbm[activation].W), np.std(rbm[activation].W)*np.sqrt(M), N)
            I_std = np.sqrt(I_mom2-I_avg**2)
            
            lg_randsol = Lattice_Gas(v, N, h, J, T, tit = 'Lattice gas model', if_plot = False)
            for s in range(N):
                lg_randsol.interactions[np.where(np.sum(v,axis=1)==s+1)] = np.random.normal(I_avg[s], I_std[s], size = int(binom(N,s+1)))
            
            if ground_truth =='lg':
                _, _, llh_randsol = lg_randsol.compute_Z_llh(v, lg, ground_truth, if_plot=False)
            else:
                _, _, llh_randsol = lg_randsol.compute_Z_llh(v, rbm_gt, ground_truth, if_plot=False)
            
            fig, ax = pl.subplots(figsize=(16,16))
            ax.set_title(r'Random interactions from empirical $W_0$ and $g$', pad=40, fontsize = 100)
            ax.scatter(np.sum(v, axis=1)[1:], lg_randsol.interactions[1:], s = 1000, label=r'$I_{k_1,...,k_s}$')
            ax.plot([], [], ls ='', label=r'$\langle \ln p_{ I_s (W_0, g)}\rangle_{gt}$='+str(np.round(llh_randsol, decimals=3)))
            ax.plot([], [], ls ='', label=r'$W_0$='+str(np.round(np.mean(rbm[activation].W), decimals=3)))
            ax.plot([], [], ls ='', label=r'$g$='+str(np.round(np.std(rbm[activation].W)*np.sqrt(M), decimals=3)))
            #ax.errorbar(np.ones((N)), I_avg[0] + b[0,:], yerr = I_mom2[0]-I_avg[0]**2, marker = 'h', capsize= 3, markersize = 6, ls ='', color='darkorange')
            #ax.errorbar(np.arange(2,N+1,1), I_avg[1:], yerr = I_mom2[1:]-I_avg[1:]**2, marker = 'h', capsize= 3, markersize = 6, ls ='', color='darkorange', label = r'$I_s$')
            ax.set_xlabel('s', fontsize = 150)
            ax.set_ylabel(r'$I_{k_1,...,k_s}$', fontsize = 150)
            ax.tick_params(labelsize=110)
            pl.grid(True)
            pl.legend(fontsize= 60)
            ax.spines['top'].set_visible(False)
            ax.spines['right'].set_visible(False)
            #pl.savefig('figures/'+tit+'_'+str(activation_function)+'.png', dpi=300, bbox_inches='tight')
            pl.show()
            
            rbm_rand = RBM( N, M, np.mean(rbm[activation].W), np.std(rbm[activation].W)*np.sqrt(M), activation, hidden_bias = cc, visible_bias = bb, init = ic)

            _, _, llh_rbmrand = rbm_rand.compute_Z_llh(v, H_d, Z_d, rbm_gt, ground_truth, if_plot=False)
            
            fig, ax = pl.subplots(figsize=(16,16))
            ax.set_title(r'Random connections from empirical $W_0$ and $g$', pad=40, fontsize = 100)
            ax.scatter(np.sum(v, axis=1)[1:], rbm_rand.mapping(if_plot=False)[1:], s = 1000, label=r'$I_{k_1,...,k_s}$')
            ax.plot([], [], ls ='', label=r'$\langle \ln p_{ I_s (W_{i\mu})}\rangle_{gt}$='+str(np.round(llh_rbmrand, decimals=3)))
            ax.plot([], [], ls ='', label=r'$W_0$='+str(np.round(np.mean(rbm[activation].W), decimals=3)))
            ax.plot([], [], ls ='', label=r'$g$='+str(np.round(np.std(rbm[activation].W)*np.sqrt(M), decimals=3)))
            #ax.errorbar(np.ones((N)), I_avg[0] + b[0,:], yerr = I_mom2[0]-I_avg[0]**2, marker = 'h', capsize= 3, markersize = 6, ls ='', color='darkorange')
            #ax.errorbar(np.arange(2,N+1,1), I_avg[1:], yerr = I_mom2[1:]-I_avg[1:]**2, marker = 'h', capsize= 3, markersize = 6, ls ='', color='darkorange', label = r'$I_s$')
            ax.set_xlabel('s', fontsize = 150)
            ax.set_ylabel(r'$I_{k_1,...,k_s}$', fontsize = 150)
            ax.tick_params(labelsize=110)
            pl.grid(True)
            pl.legend(fontsize= 60)
            ax.spines['top'].set_visible(False)
            ax.spines['right'].set_visible(False)
            #pl.savefig('figures/'+tit+'_'+str(activation_function)+'.png', dpi=300, bbox_inches='tight')
            pl.show()
            
            fig, ax = pl.subplots(figsize=(16,16))
            if ground_truth[:3]=='rbm':
                gt_I = rbm_gt.mapping(if_plot=False)
            elif ground_truth=='lg':
                gt_I = lg.interactions
            
            a = np.arange(min(np.min(gt_I), np.min(I)), max(np.max(gt_I), np.max(I)), 0.01)
            ax.plot(a, a, lw = 6, color='black', ls='dashed')
            
            for s in range(3):
                ax.scatter(gt_I[np.where(np.sum(v, axis=1) == s+1)], I[np.where(np.sum(v, axis=1) == s+1)], s=1000, label='s='+str(s+1))

            ax.set_ylabel(r'$I_{k_1,...,k_s}$', fontsize = 150)
            ax.set_xlabel(r'$I^{gt}_{k_1,...,k_s}$', fontsize = 150)
            pl.grid(True)
            ax.tick_params(labelsize=110)
            if activation =='relu':
                pl.legend(loc = 'upper left', fontsize=80)
            ax.spines['top'].set_visible(False)
            ax.spines['right'].set_visible(False)
            pl.savefig('figures/trained_gt_'+str(activation)+'.png', dpi=300, bbox_inches='tight')
            pl.show()
            
            fig, ax = pl.subplots(figsize=(8,8))
            ax.set_title('Decayness '+str(activation), fontsize = 30)
            ax.scatter(np.arange(1,N,1), Qs_final, s = 100)
            ax.set_ylabel(r'$\sqrt{\overline{ I^{(s+1)^{2}}} } / \sqrt{\overline{ I^{(s)^{2}}} }$', fontsize = 30)
            ax.set_xlabel('s', fontsize = 30)
            ax.tick_params(labelsize=25)
            pl.grid(True)
            pl.show()
            
            fig, ax = pl.subplots(figsize=(8,8))
            ax.set_title('Decayness '+str(activation), fontsize = 30)
            ax.scatter(Qs_gt, Qs_final, s = 100)
            for i in range(N-1):
                ax.scatter(Qs_gt[i], Qs_final[i], s = 100, label = 's='+str(i+1))
            ax.plot(np.arange(0, np.nanmax(Qs_gt)+0.1, np.nanmax(Qs_gt)/100), np.arange(0, np.nanmax(Qs_gt)+0.1, np.nanmax(Qs_gt)/100))
            ax.set_ylabel(r'$\sqrt{\overline{ I^{(s+1)^{2}}} } / \sqrt{\overline{ I^{(s)^{2}}} }$', fontsize = 30)
            ax.set_xlabel(r'$\sqrt{\overline{ I^{(s+1)^{2}}} } / \sqrt{\overline{ I^{(s)^{2}}} }$ ground truth', fontsize = 30)
            ax.tick_params(labelsize=25)
            pl.grid(True)
            pl.legend(fontsize = 25)
            pl.show()
    
    if ground_truth == 'lg': 
        out = [lg, H_d, Z_d, llh_lg, Q0s_gt, Qs_gt, Z_init, llh_init, I, Z_final, llh_final, Q0s_final, Qs_final, rbm]
    if ground_truth == 'rbm': 
        out = [rbm_gt, S_gt, Z_gt, llh_gt, Q0s_gt, Qs_gt, Z_init, llh_init, I, Z_final, llh_final, Q0s_final, Qs_final, rbm]
    if ground_truth == 'rbm_3body': 
        out = [rbm_gt, S_gt, Z_gt, llh_gt, Q0s_gt, Qs_gt, Z_init, llh_init, I, Z_final, llh_final, Q0s_final, Qs_final, rbm]
        
    return out

import time
import json
import pickle
import copy
from sampling_functions import sampling_functions
from sampling_functions import cumulant_relu
from gibbs_sampling import k_gibbs_steps
from gibbs_sampling import blocked_gibbs
from gibbs_sampling import AIS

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

                
