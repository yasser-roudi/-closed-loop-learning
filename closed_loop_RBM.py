#!/usr/bin/env python
# coding: utf-8

# In[1]:


import matplotlib.pyplot as pl
import numpy as np
import time
from rbm_utils import *
from matplotlib import cm
from matplotlib.colors import Normalize, ListedColormap
import os

def truncate_colormap(cmap, minval=0.3, maxval=1.0, n=256):
    new_cmap = ListedColormap(cmap(np.linspace(minval, maxval, n)))
    return new_cmap

pl.rcParams['font.family'] = 'serif'
pl.rcParams['font.serif'] = ['Times New Roman']
pl.rcParams['mathtext.fontset'] = 'custom'
pl.rcParams['mathtext.rm'] = 'Times New Roman'
pl.rcParams['mathtext.it'] = 'Times New Roman:italic'
pl.rcParams['mathtext.bf'] = 'Times New Roman:bold'

seed = int(time.time())
print(seed)
#seed = 1760599365
#seed = 1760447653
#1760563487
##################1760599365
np.random.seed(seed)
outdirectory = 'out5'+str(seed)

if not os.path.exists(outdirectory):
    os.makedirs(outdirectory)


colors = []
for i in range(3):
    colors.append( 'C'+str(i))


# In[2]:


#rbm parameters

N = 15
M = 15

#activation_functions = ['linear','step', 'relu', 'exponential']
activation_functions = ['linear']
activation = 'linear'

v = np.zeros((2**N, N), dtype =int)
for i in range(2**N):
    v[i] = np.array([int(d) for d in np.binary_repr(int(i),width=N)], dtype =int).reshape(1,N)

std_init = True

#ground truth parameters

ground_truth = 'rbm'

train_size =1000
test_size = 1000

fractions = np.arange( 0, 101, 103)
fractions = [5]
#rbm
#gt_std = 2./np.sqrt(M)
#gt_mean = 0.2
#gt_mean = 0.08
#gt_std = 2.5/np.sqrt(M)

gt_mean = 0.04
gt_std = 2.5/np.sqrt(M)

#lg

#training parameters
if activation =='linear':
    l_rate = 1e-1
    maxepoch = int(150)
else:
    l_rate = 3e-3
    maxepoch = int(500)

config_rbm_gt = [True, 'rbm', gt_mean, gt_std, N, M, l_rate, maxepoch, activation_functions]

std_init, ground_truth, gt_mean, gt_std, N, M, l_rate, maxepoch, activation_functions = config_rbm_gt


# In[3]:


#standard training from random rbm
rbm_gt = RBM( N, M, gt_mean, gt_std, activation, hidden_bias = True, visible_bias = True, init = False)
        
S_gt, Z_gt, llh_gt = rbm_gt.compute_Z_llh(v, 0., 0., rbm_gt, ground_truth, tit = 'ground truth RBM')

prob_state = {}
prob_state[0] = np.exp(-S_gt[0])/Z_gt

S_i = np.random.choice(2**N, train_size, p = prob_state[0] )
S1_i = np.random.choice(2**N, train_size, p = prob_state[0] )
Stest_i = np.random.choice(2**N, test_size, p = prob_state[0] )
'''
fig, ax = pl.subplots(figsize=(8,8))
ax.hist(S_i.flatten(), bins = train_size)
ax.set_xlabel('RBM state', fontsize = 30)
ax.set_xlabel('frequency', fontsize = 30)
ax.tick_params(labelsize=25)
pl.grid(True)
pl.show()
'''
S = {}
S[0] = np.copy(v[S_i])
S1 = np.copy(v[S1_i])
S1_0 = S1.copy()
Stest = {}
Stest[0] = np.copy(v[Stest_i])

#indeces of loglikelihood matrix are (s, l) where s is the data generated at the s-th training loop, while l is the rbm
#trained at the l-th training loop
#loops = 300
loops = 300

entropy = np.zeros((loops+1))
entropy[0] = -np.sum( np.multiply(prob_state[0], np.log(prob_state[0]) ) )

loglikelihood_test = np.zeros((loops+1,loops+1))#-np.inf
loglikelihood_train = np.zeros((loops+1,loops+1))#-np.inf
loglikelihood_train_1 = np.zeros((loops+1))#-np.inf

loglikelihood_test[0,0] = rbm_gt.log_likelihood(activation, np.log(Z_gt), Stest[0])
loglikelihood_train[0,0] = rbm_gt.log_likelihood(activation, np.log(Z_gt), S[0])
#print('log likelihood training set 1', loglikelihood_train)
loglikelihood_train_1[0] = rbm_gt.log_likelihood(activation, np.log(Z_gt), S1)
#print('log likelihood training set 2', loglikelihood_train_1)


# In[4]:


training_method = 'exact'

rbm = {}
rbm_last = {}
rbm_min = {}

rbm[0] = rbm_gt

for frac in fractions:
    
    #if frac != 0:
    np.random.shuffle(S1)
    
    for loop in range(loops):
        starttime=time.time()
        print('loop number = ',loop, 'ground truth frac = ', frac)
        #training rbm on data from previous loop
        out = training( training_method, S[loop], Stest[loop], std_init, M, l_rate, maxepoch, activation, rbm[loop], seed,outdirectory)
        rbm_last[loop+1], rbm[loop+1], rbm_min[loop+1] = out
    
        A, Z, _ = rbm[loop+1].compute_Z_llh(v, 0., 0., rbm[loop+1], ground_truth, tit = str(loop+1)+'-th RBM')
        prob_state[loop+1] = np.exp(-A[0])/Z

        #estimating entropy of the model
        entropy[loop+1] = -np.sum( np.multiply(prob_state[loop+1], np.log(prob_state[loop+1]) ) )

        #estimating log-likelihoods...
        #on the data from previous loop
        
		#loglikelihood_test[loop, loop+1] = rbm[loop+1].log_likelihood(activation, np.log(Z), Stest[loop])
        #loglikelihood_train[loop, loop+1] = rbm[loop+1].log_likelihood(activation, np.log(Z), S[loop])
       
		 #on ground truth data
        loglikelihood_test[0, loop+1] = rbm[loop+1].log_likelihood(activation, np.log(Z), Stest[0])
        loglikelihood_train[0, loop+1] = rbm[loop+1].log_likelihood(activation, np.log(Z), S[0])
         
        #generate dataset for next loop
        S_i = np.random.choice( 2**N, train_size, p = prob_state[loop+1] )
        Stest_i = np.random.choice( 2**N, test_size, p = prob_state[loop+1] )
        
        S[loop+1] = v[S_i]
        Stest[loop+1] = v[Stest_i]

        #set fraction of dataset from ground truth held out data
        S[loop+1][:int(frac/100*train_size)] = S1[:int(frac/100*train_size)]
        Stest[loop+1][:int(frac/100*test_size)] = S1[:int(frac/100*test_size)]
        endtime=time.time()
        print('time per loop = ',endtime-starttime)
        #values = (S[loop+1] * (1 << np.arange(S[loop+1].shape[1]))).sum(axis=1)
        #fig, ax = pl.subplots(figsize=(8,8))
        #ax.hist(values, bins = train_size)
        #ax.set_xlabel('states', fontsize = 30)
        #ax.set_ylabel('frequencies', fontsize = 30)
        #ax.tick_params(labelsize=25)
        #pl.grid(True)
        #pl.show()
  
        #estimating log-likelihoods on the same loop (target for training)
        #loglikelihood_test[loop+1, loop+1] = rbm[loop+1].log_likelihood(activation, np.log(Z), Stest[loop+1])
        #loglikelihood_train[loop+1, loop+1] = rbm[loop+1].log_likelihood(activation, np.log(Z), S[loop+1])
        
       # print('target log-likelihood ', loglikelihood_train[loop, loop])
       # print('log-likelihood ', loglikelihood_train[loop, loop+1])
       # print('log-likelihood ground truth data', loglikelihood_train[0, loop+1])
		 
        ''' 
        if loop%20==0:
            print('loop numer', loop)
            fig, ax = pl.subplots(figsize=(8,8))
            for l in range(loop):
                if l==0:
                    ax.scatter(l+1, loglikelihood_train[l,l+1], color = colors[0], s=50, label=r'$\theta_l,\; D_{l-1}$')
                    ax.scatter(l+1, loglikelihood_train[l,l], color = 'red', marker ='x', s=15, label=r'$\theta_{l-1},\; D_{l-1}$')
                else:
                    ax.scatter(l+1, loglikelihood_train[l,l+1], color =colors[0], s=50)
                    ax.scatter(l+1, loglikelihood_train[l,l], color = 'red', marker ='x',s=15)
            ax.scatter(range(loops+1), loglikelihood_train[0,:], color=colors[1], s = 50, label =r'$\theta_l,\; D_0$')
            ax.set_xlabel(r'training loop $l$', fontsize = 30)
            ax.set_ylabel(r'$\langle \log \; p(\theta_l|v) \rangle_{D_{l\prime}} $', fontsize = 35)
            ax.tick_params(labelsize=30)
            pl.grid(True)
            pl.legend(fontsize=25)
            #pl.savefig('fig_logL.png',dpi=300)
            pl.show()
        '''
    np.savetxt('./'+outdirectory+'/'+'loglikelihood_train'+str(frac)+'_'+str(seed)+'.txt', loglikelihood_train)
    np.savetxt('./'+outdirectory+'/'+'loglikelihood_test'+str(frac)+'_'+str(seed)+'.txt', loglikelihood_test)
    np.savetxt('./'+outdirectory+'/'+'entropy_'+str(frac)+'_'+str(seed)+'.txt', np.array(entropy))


# In[5]:

'''
import seaborn as sns
s = sns.heatmap(loglikelihood_train, vmin = np.min(loglikelihood_train[loglikelihood_train>-np.inf]), cbar_kws={'label': r'$\langle \log p(v;\theta)\rangle$'})
s.set_xlabel('RBM training loop', fontsize=20)
s.set_ylabel('data sampling loop', fontsize=20)
#pl.savefig('logp_loop.png',dpi=300)
pl.show()
'''

# In[6]:

'''
fig, ax = pl.subplots(figsize=(8,8))
blues = truncate_colormap(cm.get_cmap('viridis'))

norm_b = Normalize(vmin = np.min(fractions), vmax = np.max(fractions))

for i,frac in enumerate(fractions):

    loglikelihood_train = np.loadtxt('./'+outdirectory+'/'+'loglikelihood_train'+str(frac)+'_'+str(seed)+'.txt')
    loglikelihood_test = np.loadtxt('./'+outdirectory+'/'+'loglikelihood_test'+str(frac)+'_'+str(seed)+'.txt')
	
    for loop in range(loops):

        if loop==0 and i==0:
            ax.scatter(loop+1, loglikelihood_train[loop,loop+1], c = frac, cmap= blues, norm=norm_b, s=50, label=r'$\theta_l,\; D_{l-1}$')
            ax.scatter(loop+1, loglikelihood_train[loop,loop], color = 'red', marker ='x', s=15, label=r'$\theta_{l-1},\; D_{l-1}$')
        else:
            sc = ax.scatter(loop+1, loglikelihood_train[loop,loop+1], c = frac, cmap= blues, norm=norm_b, s=50)
            ax.scatter(loop+1, loglikelihood_train[loop,loop], color = 'red', marker ='x',s=15)
	
    if i == 0:		
        ax.scatter(range(loops+1), loglikelihood_train[0,:],marker = 's', facecolors = 'none', edgecolors='r',label =r'$\theta_l,\; D_0$')#, c = np.zeros(loglikelihood_train[0,:].shape)+frac, cmap= blues, norm=norm_b, s = 50, marker ='o', facecolors = 'none',label =r'$\theta_l,\; D_0$')      
        ax.scatter(range(loops+1), loglikelihood_test[0,:],marker = 's', facecolors = 'none', edgecolors='b',label =r'$\theta_l,\; D_{test}$')#c = np.zeros(loglikelihood_test[0,:].shape)+frac, cmap= blues, norm=norm_b, s = 50, marker ='*', label =r'$\theta_l,\; D_0,test$')
    else:
        ax.scatter(range(loops+1), loglikelihood_train[0,:],marker = '*', facecolors = 'none', edgecolors='r')#, c = np.zeros(loglikelihood_train[0,:].shape)+frac, cmap= blues, norm=norm_b, s = 50, marker ='o',facecolors = 'none')
        ax.scatter(range(loops+1), loglikelihood_test[0,:],marker = '*', facecolors = 'none', edgecolors='b')#, c = np.zeros(loglikelihood_test[0,:].shape)+frac, cmap= blues, norm=norm_b, s = 50, marker ='*')
        
ax.set_xlabel(r'training loop $l$', fontsize = 30)
ax.set_ylabel(r'$\langle \log \; p(v|\theta_l) \rangle_{D_{l\prime}} $', fontsize = 35)
ax.tick_params(labelsize=30)
pl.grid(True)
pl.legend(fontsize=25)
#cbar = fig.colorbar(sc, ax=ax, fraction=0.05, pad=0.04)
#cmin, cmax = 0., np.max(fractions)
#cbar.set_ticks([0, np.max(fractions)])
#cbar.set_label(r'$f (\%)$', labelpad =-30, fontsize=30)
#cbar.ax.tick_params(labelsize=30)
pl.savefig('fig_logL_'+str(seed)+'.png',bbox_inches= 'tight', dpi=300)
pl.show()

'''
# In[7]:

'''
fig, ax = pl.subplots(figsize=(8,8))
for i,frac in enumerate(fractions):

    entropy = np.loadtxt('entropy_'+str(frac)+'_'+str(seed)+'.txt')
    
    for loop in range(loops):
        sc = ax.scatter(loop, entropy[loop],  c = frac, cmap= blues, norm=norm_b)
        
ax.set_xlabel(r'training loop $l$', fontsize = 30)
ax.set_ylabel(r'entropy of $D_l$', fontsize = 30)
ax.tick_params(labelsize=25)
pl.grid(True)
cbar = fig.colorbar(sc, ax=ax, fraction=0.05, pad=0.04)
cmin, cmax = 0., 100
cbar.set_ticks([0, 100])
cbar.set_label('fraction of held-out data', labelpad =-30, fontsize=30)
cbar.ax.tick_params(labelsize=30)
#pl.savefig('fig_entropy.png',dpi=300)
pl.show()

'''




