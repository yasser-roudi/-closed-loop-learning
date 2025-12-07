#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Fri Jun 27 19:30:57 2025

@author: k2255751
"""

import sample_ising
import numpy as np
import matplotlib.pyplot as plt
import shelve
from scipy.optimize import fsolve

n_spins = 10;
W_0 = 0;
m_0 = 0.0
h_0 = 0#np.arctanh(m_0)
W = W_0*np.ones([n_spins,n_spins])

d = W.shape[0]
M = 200
T_eq = 500000
T = 10000000+T_eq

hprior_mean = 0.0
hprior_var = 0.5
alpha = 1
m_samples = 1
q_samples = np.ones([m_samples,n_spins])

n_simulation = 1
estimator = 'MAP'
params_string =estimator+'m0'+str(m_0)+'J0'+str(J_0)+"nspins="+str(n_spins)+",M="+str(M)+",nsims="+str(n_simulation)

m_end=np.zeros(n_simulation)
h_end=np.zeros(n_simulation)
m_100=np.zeros(n_simulation)
h_100=np.zeros(n_simulation)
sim_length = np.zeros(n_simulation)
fig1, axs1 = plt.subplots(3)

all_h = np.zeros([n_simulation,T])
all_m = np.zeros([n_simulation,T])
all_err = np.zeros([n_simulation,T])
all_h_MAP1 = np.zeros([n_simulation,T])
all_h_MAP2 = np.zeros([n_simulation,T])
all_h_MAP3 = np.zeros([n_simulation,T])

axs1[0].set_title('h,m vs t'+params_string)
for isim in np.arange(0,n_simulation):
	
	h = np.zeros(T)
	m = np.zeros(T)
	h[0] = h_0
	all_h_MAP1[isim,0]= h_0
	all_h_MAP2[isim,0]= h_0  
	all_h_MAP3[isim,0]= h_0  
	u = h[0]*np.ones(n_spins)
	samples = sample_ising.exact_sampling(u, M)
	m[0] = np.mean(samples)
	model = sample_ising.Ising(W, u)
	t = 1
	
	if estimator == 'MLE':
		while ((not (m[t-1]==1 or m[t-1]==-1)) and t<T):
			h[t] = np.arctanh(m[t-1])		
			u = h[t]*np.ones(n_spins)
			#samples = sample_ising.get_sample_gibbs(W, u, M)
			samples = sample_ising.exact_sampling(u, M)
			m[t] = np.mean(samples)
			t=t+1
	if estimator == 'MAP':	
		print('MAP')
		while ((not (m[t-1]==1 or m[t-1]==-1)) and t<T):
		
			func = lambda x : m[t-1]-np.tanh(x)-(x-hprior_mean)/(hprior_var*n_spins*M)
			h_guess = np.arctanh(m[t-1])
			h[t] = fsolve(func,h_guess)[0]
			all_err[isim,t]= func(h[t])
			J = n_spins*(1-(np.tanh(h[t-1])**2))
			h_MLE = np.arctanh(m[t-1])
			all_h_MAP1[isim,t] =h_MLE+(h_MLE-hprior_mean)/(hprior_var*J*M)
			all_h_MAP2[isim,t] =h_MLE-(hprior_mean/(hprior_var*J*M))
			all_h_MAP3[isim,t] =h_MLE
			u = h[t]*np.ones(n_spins)
			samples = sample_ising.exact_sampling(u, M)
			q_samples[0,0:6] = -1
			samples = np.concatenate([samples,q_samples])
			m[t] = np.mean(samples)
			t=t+1
			
		
	t = t-1	

	all_h[isim,0:t] = h[0:t]
	all_m[isim,0:t] = m[0:t]
	print("simulation number",isim,'convergence time',t-1)  
	sim_length[isim] = t
	m_end[isim] = m[t]
	h_end[isim] = h[t]
	m_100[isim] = m[100]
	h_100[isim] = h[100]
	if isim<=10:
		axs1[0].plot(np.arange(0,t), h[0:t], 'b')
		axs1[0].set_xlabel('iteration')
		axs1[0].set_ylabel('h')
		axs1[1].plot(np.arange(0,t), m[0:t], 'r')
		axs1[1].set_xlabel('iteration')
		axs1[1].set_ylabel('m')

max_conv_time = int(np.max(sim_length))
temp_trange = np.arange(0,max_conv_time)#,int(max_conv_time/50))

#axs1[0].errorbar(temp_trange, np.nanmean(all_h[:,temp_trange],0),np.nanstd(all_h[:,temp_trange],0),  mfc='green',marker = 'o')
#axs1[1].errorbar(temp_trange, np.nanmean(all_m[:,temp_trange],0),np.nanstd(all_m[:,temp_trange],0),  mfc='green',marker = 'o')
#axs1[0].plot(temp_trange,all_h_MAP1[0,temp_trange],'r--')
#axs1[0].plot(temp_trange,all_h_MAP2[0,temp_trange],'g--')
#axs1[0].plot(temp_trange,all_h_MAP3[0,temp_trange],'k--')
#axs1[2].plot(temp_trange,all_err[0,temp_trange],'k--')

fig2, axs2 = plt.subplots(2,2)
axs2[0,0].set_title('h,m freq for'+params_string)

histtmp = h_100
arr_hist , edges = np.histogram(histtmp, bins =100)
samp = arr_hist / (histtmp.shape[0])
axs2[0,0].bar(edges[0:-1] , samp, width=np.diff(edges))
axs2[0,0].set_xlabel('h at iteration 100')

histtmp = h_end
arr_hist , edges = np.histogram(histtmp, bins =100)
samp = arr_hist / (histtmp.shape[0])
axs2[0,1].bar(edges[0:-1] , samp, width=np.diff(edges))
axs2[0,1].set_xlabel('final h')

histtmp = m_100
arr_hist , edges = np.histogram(histtmp, bins =100)
samp = arr_hist / (histtmp.shape[0])
axs2[1,0].bar(edges[0:-1] , samp, width=np.diff(edges))
axs2[1,0].set_xlabel('m at iteration 100')

histtmp = m_end
arr_hist , edges = np.histogram(histtmp, bins =100)
samp = arr_hist / (histtmp.shape[0])
axs2[1,1].bar(edges[0:-1] , samp, width=np.diff(edges))
axs2[1,1].set_xlabel('final m')

					 
arr_hist , edges = np.histogram(sim_length, bins =100)
samp = arr_hist / (sim_length.shape[0])
fig3, axs3 = plt.subplots()
axs3.set_title('conv. t freq. for'+params_string+'\n'+'median='+str(np.median(sim_length))+',mean='+str(np.mean(sim_length))+',max='+str(np.max(sim_length))+'min='+str(np.min(sim_length)))
axs3.plot(edges[0:-1] , np.cumsum(samp))#, width=np.diff(edges))
axs3.set_xscale("log")
#axs3.set_xlim(0,T)
axs3.set_xlabel('convergence time')
fig1.savefig('h,m vs t'+params_string+".png")
fig2.savefig('h,m freq for'+params_string+".png")
fig3.savefig('conv. t freq. for'+params_string+".png")

print("prior mean, prior var",hprior_mean,hprior_var)
print("N,M,T,Teq=",n_spins,M,T,T_eq)
print("mean h","mean MAP","%.5f" % np.mean(h[T_eq:]),"%.5f" % np.mean(all_h_MAP1[0,T_eq:]))
print("var h","var MAP","%.5f" % np.var(h[T_eq:]),"%.5f" % np.var(all_h_MAP1[0,T_eq:]))
#my_shelf = shelve.open(params_string+".out",'n') # 'n' for new

#for key in dir():
#    try:
#        my_shelf[key] = globals()[key]
#        print(key)
#    except:
        #
        # __builtins__, my_shelf, and imported modules can not be shelved.
        #
#        print('ERROR shelving: {0}'.format(key))
#plt.show()

#my_shelf = shelve.open(params_string+".out")
#for key in my_shelf:
#   globals()[key]=my_shelf[key]
#my_shelf.close()


	 