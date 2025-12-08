      program ising
      implicit none
      integer n
      parameter(n=10)
      integer bin(0:n)
      real*8 w(0:n),Em1,Em2,j,h
      common/vars/w,Em1,Em2,j,h,bin
      real*8 Z,Vj,Vh,fh,fh0,fj,fj0,dh,dj
      integer i,k,m,idum,ns,it,kht,kjt,is,tmax,teq
      integer hist(-100:100,-100:100),histv(-100:100),histj(-100:100)
      real*8 Am1,Am2,hm,jm,jv,hv
      real gasdev,ran2
      external gasdev,ran2
c ... compute binomial
      idum=-922677
      ns=50
      Vj=2.d0
      Vh=2.d0
      bin(0)=1
      do k=1,n
         bin(k)=bin(k-1)*(n-k+1)/k
      end do
      hist=0
      histj=0
      histv=0
      J=0.d0
      h=0.d0
      tmax=10005000
      teq=5000
      it=-teq
      hm=0.d0
      jm=0.d0
      hv=0.d0
      jv=0.d0
      call theo
c     compute averages
 1    Am1=0.d0
      Am2=0.d0
      do is=1,ns
         Z=ran2(idum)
         k=0
 5       Z=Z-w(k)
         if (Z.gt.0) then
            k=k+1
            go to 5
         end if
         m=n-2*k
         Am1=Am1+(m-Am1)/float(is)
         Am2=Am2+(m*m-Am2)/float(is)
      end do
      Am2=Am2/(2*n)
      kht=0
      dh=0.01
 10   kjt=0
      dj=0.01
 20   fj=ns*Am2-Em2*(ns+1)-j/Vj
c      fj=Am2-Em2-j/Vj
      if (kjt.gt.0) then
         dj=-dj*fj/(fj-fj0)
         dj=0.4*dj/sqrt(1.d0+10000*dj*dj)
      end if
      j=j+dj
      kjt=kjt+1
      fj0=fj
      call theo
      if (abs(dj).gt.1.d-6) go to 20
c      fh=Am1-Em1-h/Vh
      fh=ns*Am1-Em1*(ns+1)-h/Vh
      if (kht.gt.0) then
         dh=-dh*fh/(fh-fh0)
         dh=0.4*dh/sqrt(1.d0+10000*dh*dh)
      end if
      h=h+dh
      kht=kht+1
      fh0=fh
      call theo
      if (abs(dh).gt.1.d-6) go to 10
      it=it+1
      if (it.gt.0) then
         hm=hm+(h-hm)/float(it)
         jm=jm+(j-jm)/float(it)
         hv=hv+(h*h-hv)/float(it)
         jv=jv+(j*j-jv)/float(it)
      end if
      if (mod(it,100).eq.0) write(10,*) it,h,j
      if (mod(it,100).eq.0) write(6,*) it,h,j
      i=nint(10*j)
      k=nint(10*h)
      hist(k,i)=hist(k,i)+1
      histv(k)=histv(k)+1
      histj(i)=histj(i)+1
      if (it.lt.tmax) go to 1
      hv=hv-hm*hm
      jv=jv-jm*jm
      print *,hm,jm,hv,jv
      do k=-100,100
         do i=-100,100
            if (hist(k,i).gt.0) write(11,*) k,i,hist(k,i)
         end do
      end do
      write(11,*) ''
      write(11,*) ''
      do k=-100,100
         if (histv(k).gt.0) write(11,*) k,histv(k)
      end do
      write(11,*) ''
      write(11,*) ''
      do i=-100,100
         if (histj(i).gt.0) write(11,*) i,histj(i)
      end do
      
      end

      subroutine theo
      implicit none
      integer n
      parameter(n=10)
      integer bin(0:n)
      real*8 w(0:n),Em1,Em2,j,h
      common/vars/w,Em1,Em2,j,h,bin
      real*8 Z,e0
      integer k,m
      e0=n*log(2.d0)
c     ... compute Z
 10   Z=0.d0
      do k=0,n
         m=n-2*k
         w(k)=bin(k)*exp((j*m/float(2*n)+h)*m-e0)
         Z=Z+w(k)
      end do
c ... compute expected values
      Em1=0.d0
      Em2=0.d0
      do k=0,n
         w(k)=w(k)/Z
         m=n-2*k
         Em1=Em1+w(k)*m
         Em2=Em2+w(k)*m*m
      end do
      Em2=Em2/(2*n)
      return
      end

      
      FUNCTION ran2(idum)
      INTEGER idum,IM1,IM2,IMM1,IA1,IA2,IQ1,IQ2,IR1,IR2,NTAB,NDIV
      REAL ran2,AM,EPS,RNMX
      PARAMETER (IM1=2147483563,IM2=2147483399,AM=1./IM1,IMM1=IM1-1,
     *IA1=40014,IA2=40692,IQ1=53668,IQ2=52774,IR1=12211,IR2=3791,
     *NTAB=32,NDIV=1+IMM1/NTAB,EPS=1.2e-7,RNMX=1.-EPS)
      INTEGER idum2,j,k,iv(NTAB),iy
      SAVE iv,iy,idum2
      DATA idum2/123456789/, iv/NTAB*0/, iy/0/
      if (idum.le.0) then
        idum=max(-idum,1)
        idum2=idum
        do 11 j=NTAB+8,1,-1
          k=idum/IQ1
          idum=IA1*(idum-k*IQ1)-k*IR1
          if (idum.lt.0) idum=idum+IM1
          if (j.le.NTAB) iv(j)=idum
11      continue
        iy=iv(1)
      endif
      k=idum/IQ1
      idum=IA1*(idum-k*IQ1)-k*IR1
      if (idum.lt.0) idum=idum+IM1
      k=idum2/IQ2
      idum2=IA2*(idum2-k*IQ2)-k*IR2
      if (idum2.lt.0) idum2=idum2+IM2
      j=1+iy/NDIV
      iy=iv(j)-idum2
      iv(j)=idum
      if(iy.lt.1)iy=iy+IMM1
      ran2=min(AM*iy,RNMX)
      return
      END



      FUNCTION gasdev(idum)
      INTEGER idum
      REAL gasdev
CU    USES ran2
      INTEGER iset
      REAL fac,gset,rsq,v1,v2,ran2
      SAVE iset,gset
      DATA iset/0/
      if (iset.eq.0) then
1       v1=2.*ran2(idum)-1.
        v2=2.*ran2(idum)-1.
        rsq=v1**2+v2**2
        if(rsq.ge.1..or.rsq.eq.0.)goto 1
        fac=sqrt(-2.*log(rsq)/rsq)
        gset=v1*fac
        gasdev=v2*fac
        iset=1
      else
        gasdev=gset
        iset=0
      endif
      return
      END
