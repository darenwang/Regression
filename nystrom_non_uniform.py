import numpy as np

try:
    from scipy.linalg import eigh as scipy_eigh
except ImportError:  # Fall back to NumPy for small/minimal environments.
    scipy_eigh = None


def smallest_eigh(target_mat, rank):
    if scipy_eigh is not None:
        return scipy_eigh(target_mat, subset_by_index=[0, rank-1])
    vals, vecs = np.linalg.eigh(target_mat)
    return vals[:rank], vecs[:, :rank]


class form_nystrom_matrix:
    def __init__(self,dim,N,n,s):
        self.dim=dim
        self.N = N
        self.n = n
        self.s =s 
    def compute(self, basis_xy):
        
        dp_M= [[] for __ in range(self.dim)]
        dp_W= [[] for __ in range(self.dim)]
        I_index =  np.random.choice(self.N, size=min(self.s,self.N), replace=False)
        temp= basis_xy[self.dim-1][I_index,:] 
        dp_M[self.dim-1] = basis_xy[self.dim-1] @ temp.T
        dp_W[self.dim-1]= temp@temp.T
        
        for j in range(self.dim-2,0,-1):
            temp= basis_xy[j][I_index,:] 
            
            dp_M[j]= dp_M[j+1]* (basis_xy[j] @ temp.T)
            dp_W[j]= dp_W[j+1] * (temp@temp.T)
        return dp_M, dp_W





class cores_initialization:
    def __init__(self, N,dim,n ,ranks,s,basis_mat, y_train) -> None:
        self.N=N
        self.dim=dim
        self.n=n
        #ranks are size dim vector and ranks[j] is the rank of the j-th coordinate
        self.ranks=ranks

        self.core_set=[]
        #self.core_set[j] is the j-th core of size (rank[j-1], n, rank[j]) 
        ## basis_mat[i][j][k] corresponds to  phi_k(X_i(j)). 
        #i is the label of data 
        #j is the coordinate of data
        #k is label of basis
        #I do not like np.copy here. It is costly
        #However, I want to make sure basis_mat is not touched in this function
        self.basis_xy =  basis_mat.transpose(1, 0, 2).copy()
        
        self.basis_xy[0, :, :] = self.basis_xy[0, :, :] * y_train[:, None]

        self.dp_M, self.dp_W = form_nystrom_matrix(dim, N, n,s).compute(self.basis_xy)
        self.basis_xy=list(self.basis_xy)
    def all_cores(self):
         
        
        for j in range(0,self.dim-1):
            #compute the symmetric targeted matrix
            
            target_mat= self.basis_xy[j].T @ self.dp_M[j+1] @  np.linalg.pinv( self.dp_W [j+1], rcond=1e-8) @self.dp_M[j+1].T @self.basis_xy[j]
            
            target_mat= -1*(target_mat+ target_mat.T)*0.5
            _, G_cur = smallest_eigh(target_mat, self.ranks[j])
            #G_cur=np.linalg.svd(target_mat , full_matrices=False, hermitian=True)[0][:,:self.ranks[j]]

             
            
            if j==0:
                G_cur_tensor= G_cur
            if j>0:
                #G_cur is shape (ranks[j-1]*n ,ranks[j])
                G_cur_tensor =G_cur.reshape(self.ranks[j-1],self.n,self.ranks[j])
            self.core_set.append(G_cur_tensor)
            #self.core_set[j] is shape (ranks[j-1],n, ranks[j ])
            
            
            
            #print(self.basis_mat[0][j].shape)
            #i=0
            #print(np.tensordot(G_cur,self.basis_mat[0][j],axes=(0,0)))
            #print(np.outer( np.tensordot(G_cur,self.basis_mat[i][j],axes=(0,0)), self.basis_mat[i][j+1] ).reshape(-1))
            #G_cur is shape ( ranks[j-1]*n ,rank[j] )
            #self.basis_xy[i][j ] is shape (N, ranks[j-1]*n )
            #the updated version of self.basis_xy[j+1] is  shape (N, ranks[j]*n)
            
            A_temp =  self.basis_xy[j] @ G_cur
            B_temp = self.basis_xy[j+1]
            
            self.basis_xy[j+1] = (A_temp[:, :, None] * B_temp[:, None, :]).reshape(self.N, -1)
        
        #print(self.ranks)
        ###last core
        G_temp =self.basis_xy[self.dim-1].sum(axis=0) 
        self.core_set.append(G_temp.reshape(self.ranks[self.dim-2],self.n)    )

        return self.core_set 


#####################



