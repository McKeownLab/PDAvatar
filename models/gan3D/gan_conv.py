import torch
from torch import nn
from torch.nn import functional as F,Parameter
from torch.autograd import Variable
from torchvision.transforms.functional import gaussian_blur

class Generator(nn.Module):
    """
    Generator Class
    Values:
        input_dim: the dimension of the input vector, a scaler
        ts_chan: the number of channels in the time series, fitted for the dataset used, a scaler
        hidden_dim: the inner dimension, a scaler
    """
    def __init__(self,input_dim=66,hidden_dim=512,output_dim=1,kernel_sizes=[5,8,15],stride=5):
        super(Generator, self).__init__()
        self.input_dim = input_dim
        # build the neural network
        self.gen = nn.Sequential(
            self.make_gen_block(input_dim,128, kernel_size=kernel_sizes[0],stride=stride),
            self.make_gen_block(128,64, kernel_size=kernel_sizes[1],stride=stride),
            self.make_gen_block(64,output_dim, kernel_size=kernel_sizes[2],stride=stride,final_layer=True)
        )
    def make_gen_block(self,input_channels,output_channels,kernel_size=3,stride=1,final_layer=False):
        if not final_layer:
            return nn.Sequential(
                nn.ConvTranspose1d(input_channels,output_channels,kernel_size,stride),
                #nn.BatchNorm1d(output_channels),
                nn.LeakyReLU(inplace=True),
            )
        else:
            return nn.Sequential(
                nn.ConvTranspose1d(input_channels,output_channels,kernel_size,stride),
                nn.Tanh(),
            )
    def forward(self,noise):
        return self.gen(noise)
    def get_gen(self):
        return self.gen

class LSTMGenerator(nn.Module):
    """Generator with LSTM"""
    def __init__(self, latent_dim, ts_dim, channels, hidden_dim=256, num_layers=2, bidirectional=True):
        super(LSTMGenerator, self).__init__()

        self.ts_dim = ts_dim
        self.hidden_dim = hidden_dim
        self.channels = channels
        
        self.lstm = nn.LSTM(latent_dim, hidden_dim, num_layers, batch_first=True)
        self.conv1d = nn.Conv1d(1, 3, 5, padding='same')
        self.linear = nn.Linear(hidden_dim, ts_dim)


    def forward(self, x):
       
        x = x.reshape(x.shape[0], 1, x.shape[1]*x.shape[2])
        out, _ = self.lstm(x) #batch, seq, channels
        # print(out.shape)
        out = self.linear(out.view(x.size(0) , self.hidden_dim))
        # print(out.shape)
        out = out.view(x.size(0), self.channels, self.ts_dim//self.channels) #(batch, axis, seq)
        # print('gen shape: ', out.shape)

        #alternative arch
        # # x is (batch, noise_len, 1)
        # x = x.view(x.shape[0],x.shape[1])
        # x = self.linear(x)
        # x = x.view(x.shape[0],x.shape[1],1)
        # out, _ = self.lstm(x)
        # out = out.transpose(2,1)
        # # print('gen shape: ', out.shape)
        
        return out

class Conditional_LSTMGenerator(nn.Module):
    """Generator with LSTM"""
    def __init__(self, latent_dim, ts_dim, channels, hidden_dim=256, num_layers=2, bidirectional=True):
        super(Conditional_LSTMGenerator, self).__init__()

        self.ts_dim = ts_dim
        self.hidden_dim = hidden_dim
        self.channels = channels
        
        self.lstm = nn.LSTM(latent_dim*2, hidden_dim, num_layers, batch_first=True) #increase latent dim for cond
        self.conv1d = nn.Conv1d(1, 3, 5, padding='same')
        self.linear = nn.Linear(hidden_dim, ts_dim)
        self.linear_cond = nn.Linear(ts_dim*2,64) #Number of conds
        self.linear_inits = nn.Linear(6,3) #Init calc

    def forward(self, x, init, cond):
        # if cond.ndim > 3:
            # cond = torch.mean(cond,axis=1) #Average conditional vectors for now
        # reshape cond from (batch, ax, t) to (batch, 1 32) and concat with x
        cond = cond.reshape(cond.shape[0],cond.shape[1]*cond.shape[2]*cond.shape[3]) #(batch,ax*t*cond)
        cond = self.linear_cond(cond)
        cond = cond.reshape(cond.shape[0],cond.shape[1],1) #(batch,32,1) should be same as x
        x = torch.cat((x,cond),axis=-1)

        x = x.reshape(x.shape[0], 1, x.shape[1]*x.shape[2]) #Input should be (batch, seq, axis+cond)
        out, _ = self.lstm(x) #batch, seq, channels
        out = self.linear(out.view(x.size(0) , self.hidden_dim))
        out = out.view(x.size(0), self.channels, self.ts_dim//self.channels) #(batch, axis, seq)
        out[:,:,0] = self.linear_inits(torch.cat((out[:,:,0],init),axis=-1))
        #smoothing layer
        kernel = Variable(torch.FloatTensor([[[.006,.061,.383,.242,.061,.006]]]))
        out = F.conv1d(out,kernel)
        # print('gen shape: ', out.shape)
        
        return out

class AltConditional_LSTMGenerator(nn.Module):
    """Generator with LSTM"""
    def __init__(self, latent_dim, ts_dim, hidden_dim=256, num_layers=2, bidirectional=True):
        super(AltConditional_LSTMGenerator, self).__init__()

        self.ts_dim = ts_dim #number of output features (axes)
        self.hidden_dim = hidden_dim
        self.lstm = nn.LSTM(1+3*(1+0), hidden_dim, num_layers, batch_first=True) #latent dim +3axes*(conditions+numinits)
        self.lstm2 = nn.LSTM(hidden_dim,3,num_layers=1)
        self.linear = nn.Linear(latent_dim, ts_dim) #ts_dim = time steps
        # self.linear_inits = nn.Linear(3,3*30) #Init calc (2 init conditions*3 --> output shape)
        # self.linear_inits2 = nn.Linear(2*3*30,3*30) #Init calc2


    def forward(self, x, init, cond):
        # x is (batch, latent, 1)
        # cond is (batch, 2, ax, t)
        # init is (batch, ax)

        #Handle init
        #if len(init.shape)==3:
        #    init = torch.transpose(init, 1,2) #(batch, numinits, ax)
        #    init = torch.unsqueeze(init,axis=-1) #(batch, numinits,ax,1)
        #else:
        #    init = torch.unsqueeze(torch.unsqueeze(init,axis=1),axis=-1) #(batch, 1,ax,1)
        ##init is (batch, numinits, ax, 1)
        #init = init.repeat([1,1,1,30]) #(batch,numinits,ax,t)
        #cond = torch.cat((init, cond),axis=1) #(batch, numcond+numinits, ax, t)

        x = self.linear(x[:,:,0]) # (batch, t)
        x = torch.unsqueeze(x,axis=-1)# (batch, t, 1)
        cond = torch.reshape(cond, [cond.shape[0], cond.shape[1]*cond.shape[2],cond.shape[3]]) #(batch, (numcond+numinit)*ax, t)
        cond = torch.transpose(cond, 1, 2) #(batch, t, (numcond+numinit)*ax)
        #print(x.shape,cond.shape)
        x = torch.cat((x,cond),axis=-1) #(batch, t, (1+numcond+numinit)*ax)

        out, _ = self.lstm(x) #batch, seq, channels
        out,_ = self.lstm2(out) #batch, seq, 3
        out = torch.transpose(out,1,2) #batch, 3, seq

        #Try smoothing

        # print('gen shape: ', out.shape)
        
        return out

class Discriminator(nn.Module):
    """
    Discriminator Class
    Values:
        ts_chan: the number of channels in the time series
        hidden_dim: the inner dimension, a scaler
        [32,3,178] -> [32,2,30] -> [32,1,1]
    """
    def __init__(self, ts_chan=3, hidden_chan=2,kernel_sizes=[20,25],stride=5):
        super(Discriminator,self).__init__()
        self.disc = nn.Sequential(
            self.make_disc_block(ts_chan,hidden_chan,kernel_size=kernel_sizes[0],stride=stride),
            self.make_disc_block(hidden_chan,1,kernel_size=kernel_sizes[1],stride=stride,final_layer=True),
        )
    def make_disc_block(self, input_channels,output_channels,kernel_size=3,stride=1,final_layer=False):
        if not final_layer:
            return nn.Sequential(
                nn.Conv1d(input_channels,output_channels,kernel_size,stride),
                nn.BatchNorm1d(output_channels),
                nn.LeakyReLU(0.2, inplace=True),
            )
        else:
            return nn.Sequential(
                nn.Conv1d(input_channels,output_channels,kernel_size,stride),
                #nn.BatchNorm1d(output_channels),
                #nn.Sigmoid()
                #nn.Tanh()
                #torch.flatten(),
                #nn.Linear(output_channels, 1),
                nn.Sigmoid()
            )
    def forward(self,ts):
        """
        Function for completing a forward pass of the discriminator: given a time series tensor,
        returns a 1-dim tensor representing fake/real.
        
        Parameters:
        ts: a time series tensor with dimension(ts_chan)
        """
        disc_pred = self.disc(ts)
        #disc_pred = disc_pred
        return disc_pred
    def get_disc(self):
        return self.disc

class LSTMDiscriminator(nn.Module):
    """Discriminator with LSTM"""
    def __init__(self, ts_dim, hidden_dim=256, num_layers=2, bidirectional=True):
        super(LSTMDiscriminator, self).__init__()
        
        self.hidden_dim = hidden_dim

        self.lstm = nn.LSTM(ts_dim, hidden_dim, num_layers, batch_first=True)
        self.linear = nn.Sequential(nn.Linear(hidden_dim, 1), nn.Sigmoid()) 
        self.linear_alt = nn.Linear(hidden_dim, 1)
        self.linear_alt2 = nn.Sequential(nn.Linear(150, 1),nn.Sigmoid())

    def forward(self, x):
        x = x.reshape(x.shape[0],1,-1)
        out, _ = self.lstm(x)
        out = self.linear(out.view(x.size(0) * x.size(1), self.hidden_dim))
        out = out.view(x.size(0),x.size(1))
        # print('disc shape: ',out.shape)
        return out

        #alt arch
        # x = x.transpose(2,1) #x = (batch, seq, features)
        # out, _ = self.lstm(x) #out = (batch, seq, hidden_dim)
        # out = self.linear_alt(out)[:,:,0] #out = (batch, seq,1)
        # out = self.linear_alt2(out) #out = (batch,1)
        # # print('disc shape: ',out.shape)
        return out

class Conditional_LSTMDiscriminator(nn.Module):
    """Discriminator with LSTM"""
    def __init__(self, ts_dim, hidden_dim=256, num_layers=2, bidirectional=True):
        super(Conditional_LSTMDiscriminator, self).__init__()
        
        self.hidden_dim = hidden_dim

        self.lstm = nn.LSTM(ts_dim*2+6, hidden_dim, num_layers, batch_first=True) #ts_dim times 2 for cond
        self.linear = nn.Sequential(nn.Linear(hidden_dim, 1), nn.Sigmoid()) 

    def forward(self, x,init,cond):
        if cond.ndim > 3:
            cond = torch.mean(cond,axis=1) #Average conditional vectors for now
        cond = cond.reshape(cond.shape[0],1, cond.shape[1]*cond.shape[2]) #(batch,1,ax*t)
        x = x.reshape(x.shape[0],1,-1) #(batch,1,ax*t)
        x = torch.cat((x,cond),axis=-1) #(batch,1,2*ax*t)
        if len(init.shape)== 3:
            init = torch.reshape(init,[init.shape[0],1,-1]) #init is batch,1,3*numinits
            x = torch.cat((init,x),axis=-1)
        else:
            x = torch.cat((torch.unsqueeze(init,axis=1),x),axis=-1) #init is batch,1,3*numinits after unsqueeze
        out, _ = self.lstm(x)
        # print(out.shape)
        out = self.linear(out.view(x.size(0) * x.size(1), self.hidden_dim))
        out = out.view(x.size(0),x.size(1))
        # print('disc shape: ',out.shape)
        return out

class AltConditional_LSTMDiscriminator(nn.Module):
    """Discriminator with LSTM"""
    def __init__(self, ts_dim, hidden_dim=256, num_layers=2, bidirectional=True):
        super(AltConditional_LSTMDiscriminator, self).__init__()
        
        self.hidden_dim = hidden_dim

        self.lstm = nn.LSTM(3*(1+1), hidden_dim, num_layers, batch_first=True) #input features are axes*(num conds+1)
        self.linear = nn.Sequential(nn.Linear(hidden_dim, 1), nn.Sigmoid()) 

    def forward(self, x,init,cond):
        #cond is (batch,numconds, ax, t)
        #x is (batch, ax, t)
        cond = cond.reshape(cond.shape[0],cond.shape[1]*cond.shape[2], -1) #(batch,numconds*ax,t)
        x = torch.cat((x,cond),axis=1) #(batch,(numconds+1)*ax,*t)
        x = torch.transpose(x,1,2) #(batch, seq, hidden)
        out, _ = self.lstm(x) #batch, hidden dim, seq
        #print(out.shape)
        out = self.linear(out[:,-1,:]) #classify on last hidden state
        #print('disc shape: ',out.shape)
        return out


class Discriminator_a(nn.Module):
    """
    Discriminator Class
    Values:
        ts_chan: the number of channels in the time series
        hidden_dim: the inner dimension, an int
    """
    def __init__(self, ts_chan=3, hidden_chan=2, output_chan=1,kernel_sizes=[20,25],stride=5):
        super(Discriminator_a,self).__init__()
        self.disc = nn.Sequential(
            self.make_disc_block(ts_chan,hidden_chan,kernel_size=kernel_sizes[0],stride=stride),
            self.make_disc_block(hidden_chan,output_chan,kernel_size=kernel_sizes[1],stride=stride,final_layer=True),
        )
    def make_disc_block(self, input_channels,output_channels,kernel_size=3,stride=1,final_layer=False):
        if not final_layer:
            return nn.Sequential(
                nn.Conv1d(input_channels,output_channels,kernel_size,stride),
                nn.BatchNorm1d(output_channels),
                nn.LeakyReLU(0.2, inplace=True),
            )
        else:
            return nn.Sequential(
                nn.Conv1d(input_channels,output_channels,kernel_size,stride),
                #nn.BatchNorm1d(output_channels),
                nn.Sigmoid()
                #nn.Tanh()
            )
    def forward(self,ts):
        """
        Function for completing a forward pass of the discriminator: given a time series tensor,
        returns a 1-dim tensor representing fake/real.
        
        Parameters:
        ts: a time series tensor with dimension(ts_chan)
        """
        disc_pred = self.disc(ts)
        return disc_pred
    def get_disc(self):
        return self.disc


class Central_Discriminator(nn.Module):
    def __init__(self, n_samples, alpha):
        super(Central_Discriminator, self).__init__()
        self.model = nn.Sequential(
            nn.Linear(n_samples, 512),
            # nn.BatchNorm1d(256),
            nn.LeakyReLU(alpha),
            # nn.Dropout(0.1),
            nn.Linear(512, 256),
            # nn.BatchNorm1d(256),
            nn.LeakyReLU(alpha),
            # nn.Dropout(0.1),
            nn.Linear(256, 128),
            # nn.BatchNorm1d(128),
            nn.LeakyReLU(alpha),
            # nn.Dropout(0.1),
            nn.Linear(128, 64),
            # nn.BatchNorm1d(64),
            nn.LeakyReLU(alpha),
            # nn.Dropout(0.1),
            nn.Linear(64, 1),
            nn.Sigmoid(),
        )

    def forward(self, x):
        #print("CentralDiscShape:", x.shape)
        output = self.model(x)
        return output
        
        
class Central_Discriminator_cond(nn.Module):
    def __init__(self):
        super(Central_Discriminator_cond, self).__init__()
        self.hidden_dim = 512
        self.num_layers = 1
        self.lstm = nn.LSTM(1*(1+15), self.hidden_dim, self.num_layers, batch_first=True) #input features are axes*(num conds+joints)
        #self.drop = nn.Dropout(0.3)
        self.linear = nn.Sequential(nn.Linear(self.hidden_dim, 1), nn.Sigmoid())
         

    def forward(self, x,cond):
        #cond is (batch,numconds, ax, t)
        #x is (batch, joints, ax, t)
        x = torch.cat((x,cond),axis=1) #(batch,(numconds+joints),ax,*t)
        x = x.reshape(x.shape[0],x.shape[1]*x.shape[2], -1) #(batch,(numconds+joints)*ax,t)
        x = torch.transpose(x,1,2) #(batch, t, (numconds+joints)*ax)
        out, _ = self.lstm(x) #batch, seq, hidden dim
        # print(out.shape)
        out = self.linear(out[:,-1,:]) #classify on last hidden state
        
        # print('disc shape: ',out.shape)
        return out
