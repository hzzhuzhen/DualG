#!/usr/bin/env python
# -*- coding: UTF-8 -*-


import torch
import torch.nn as nn
import torch.nn.functional as F
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
# mix-loss:CrossEntropyLoss
from weight_loss import CrossEntropyLoss as CE

class GatedAttentionLayerV(nn.Module):
    def __init__(self, dim=512):
        super(GatedAttentionLayerV, self).__init__()
        # self.dim = dim
        self.dim = dim
        # self.linear = nn.Linear(dim, 1): 
        self.linear = nn.Linear(dim, 1)

    def forward(self, features, W_V, b_V):
        out = F.linear(features, W_V, b_V)
        out_tanh = torch.tanh(out)
        return out_tanh

# GatedAttentionLayerU 
class GatedAttentionLayerU(nn.Module):
    def __init__(self, dim=512):
        super(GatedAttentionLayerU, self).__init__()
        self.dim = dim
        self.linear = nn.Linear(dim, 1)

    def forward(self, features, W_U, b_U):
        out = F.linear(features, W_U, b_U)
        out_sigmoid = torch.sigmoid(out)
        return out_sigmoid

class MixLossAttentionLayer(nn.Module):
    def __init__(self, dim=512):
        super( MixLossAttentionLayer, self).__init__() 
        self.dim = dim 
        self.linear = nn.Linear(dim, 1) 

    def forward(self, features, W_1, b_1, isMixLoss = True):
        if isMixLoss:
            out_c = F.linear(features, W_1, b_1)
            out = out_c - out_c.max()
            out = out.exp()
            out = out.sum(1, keepdim=True)
            alpha = out / out.sum(0)
            alpha01 = features.size(0)*alpha.expand_as(features)
            context = torch.mul(features, alpha01)
        else: 
            context = features
            alpha = torch.zeros(features.size(0),1)
        return context, out_c, alpha

class MixLossPlusAttentionLayer(nn.Module):
    def __init__(self, dim=512):
        super( MixLossPlusAttentionLayer, self).__init__() 
        self.dim = dim 
        self.linear = nn.Linear(dim, 1) 

    def forward(self, features, W_1, b_1, isMixLoss = True):
        if isMixLoss:
            out_c = F.linear(features, W_1, b_1)
            out = out_c - out_c.max()
            out = out.exp()
            out = out.sum(1, keepdim=True)
            alpha = out / out.sum(0)
            alpha01 = features.size(0)*alpha.expand_as(features)
            context = torch.mul(features, alpha01)
        else: 
            context = features
            alpha = torch.zeros(features.size(0),1)
        return context, out_c, alpha
class MixGatedAttentionLayerV(nn.Module):
    def __init__(self, dim=512):
        super(MixGatedAttentionLayerV, self).__init__()
        self.dim = dim
        self.linear = nn.Linear(dim, 1)
    def forward(self, features, W_V, b_V):
        out = F.linear(features, W_V, b_V)
        out_tanh = torch.tanh(out)
        return out_tanh,out

class MixGatedAttentionLayerU(nn.Module):
    def __init__(self, dim=512):
        super(MixGatedAttentionLayerU, self).__init__()
        self.dim = dim
        self.linear = nn.Linear(dim, 1)
    def forward(self, features, W_U, b_U):
        out = F.linear(features, W_U, b_U)
        out_sigmoid = torch.sigmoid(out)
        return out_sigmoid,out




# DualManifoldLossGatedPlusAttention 
class DualManifoldLossGatedAttention(nn.Module):
    def __init__(self, args):
        super(DualManifoldLossGatedAttention, self).__init__()
        self.args = args
        self.L = self.args.L  
        self.D = 128
        self.K = 1
        self.nr_fea = self.args.nr_fea
        self.la = args.la
        self.mix_loss_rate = args.mix_loss_rate
        self.fc = nn.Conv2d(in_channels=50, out_channels=self.args.nr_class, kernel_size=1, stride=1, bias=False)
        # 1st extractor
        self.feature_extractor_part1 = nn.Sequential(
            nn.Conv2d(1, 20, kernel_size=5),
            nn.ReLU(),
            nn.MaxPool2d(2, stride=2),
            nn.Conv2d(20, 50, kernel_size=5),
            nn.ReLU(),
            nn.MaxPool2d(2, stride=2)
        )
        # second extractor
        self.feature_extractor_part2 = nn.Sequential(
            nn.Linear(50 * 4 * 4, self.L),
            nn.Dropout(),
            nn.ReLU(),
        )
        # third extractor
        self.feature_extractor_part1_small = nn.Sequential(
            nn.Linear(self.nr_fea, self.L),
            nn.Dropout(),
            nn.ReLU(),
        )

        self.att_layer = MixLossAttentionLayer(self.L)
        self.linear = nn.Linear(self.L*self.K, self.args.nr_class)
        self.criterion = torch.nn.CrossEntropyLoss(size_average=True)
        self.weight_criterion = CE(aggregate='mean')
        
        self.att_layer_V = GatedAttentionLayerV(self.L)
        self.att_layer_U = GatedAttentionLayerU(self.L)
        self.linear_V = nn.Linear(self.L * self.K, self.args.nr_class)
        self.linear_U = nn.Linear(self.L * self.K, self.args.nr_class)
        self.linear_V2 = nn.Linear(self.args.nr_class, self.args.nr_class)
        self.linear_U2 = nn.Linear(self.args.nr_class, self.args.nr_class)
        
        self.att_layer_MV = MixGatedAttentionLayerV(self.L)
        self.att_layer_MU = MixGatedAttentionLayerU(self.L)
        self.linear_MV = nn.Linear(self.L * self.K, self.args.nr_class)

        self.attention_weights = nn.Sequential(
            nn.Linear(self.args.nr_class, self.D),
            nn.ReLU(),
            nn.Linear(self.D, self.K),
        )
        self.classifier = nn.Sequential(
            nn.Linear(self.L * self.K, self.args.nr_class),
            nn.Sigmoid()
        )
    def forward(self, X, args,isMixLoss = False):
        Y_prob = None
        A = None
        out_c = None 
        if self.args.ds in ["MNIST_MIPL", "FMNIST_MIPL"]:
            X = X.squeeze(0)
            H = self.feature_extractor_part1(X)
            H2 = H.view(-1, 50 * 4 * 4)
            H2 = self.feature_extractor_part2(H2)
        else: 
            X = X.float()
            X = X.view(-1, args.nr_fea)
            H = self.feature_extractor_part1_small(X)
            H2 = H
        if not isMixLoss:
            A_V = self.att_layer_V(H2, self.linear_V.weight, self.linear_V.bias)
            A_U = self.att_layer_U(H2, self.linear_V.weight, self.linear_V.bias)
            A = self.attention_weights(A_V * A_U) 
            A = torch.transpose(A, 1, 0)
            A = torch.sigmoid(A)
            M = torch.mm(A, H2) / torch.sum(A)   
            Y_prob = self.classifier(M) 
        if isMixLoss:
            A_MV,MidV_out = self.att_layer_MV(H2, self.linear_MV.weight, self.linear_MV.bias) 
            A_MU,MidU_out = self.att_layer_MU(H2, self.linear_MV.weight, self.linear_MV.bias)
            A_MUV=A_MV * A_MU
            out_c = A_MUV
            A = self.attention_weights(A_MUV) 
            A = torch.transpose(A, 1, 0) 
            A = torch.sigmoid(A)
            M = torch.mm(A, H2) / torch.sum(A)   
            Y_prob = self.classifier(M)         
        return Y_prob, A ,out_c
       
    def full_mix_loss_deepm(self, A,out_c, prediction, target, args,Y_train_lp_iter, isMixLoss = False):
        Y_candiate = torch.zeros(target.shape).to(device)
        Y_candiate[target > 0] = 1
        prediction_mask = prediction * Y_candiate
        new_prediction = prediction_mask / prediction_mask.sum(dim=1).repeat(prediction_mask.size(1), 1).transpose(0, 1)
        entropy_Y = - target * torch.log(prediction)
        entropy_A = - A * torch.log(A)

        mix_loss = 0
        if isMixLoss and args.current_epoch > (args.epochs/2):
            target_max_value = torch.argmax(target).to(device) 
            instance_labels = target_max_value * torch.squeeze(torch.ones(A.size(1),1)).type(torch.LongTensor).to(device) #[36,1]
            mix_loss = self.weight_criterion(out_c, instance_labels, weights=torch.squeeze(A))
        
        deepm_loss = 0
        if Y_train_lp_iter is not None:
            Y_train_lp_iter = torch.from_numpy(Y_train_lp_iter).float().detach().cuda()
            Y_train_pred_iter = new_prediction.squeeze(0) 
            deepm_loss = F.mse_loss(Y_train_pred_iter, Y_train_lp_iter)

        sp_loss = 0            
        idx_candidate = torch.squeeze(torch.nonzero(torch.squeeze(Y_candiate)))
        prob_candidate = torch.squeeze(prediction_mask)[idx_candidate]
        sp_loss = torch.norm(prob_candidate, p=1, dim=0)
        loss = (torch.sum(entropy_Y)) / entropy_Y.size(0) + args.w_entropy_A * (torch.sum(entropy_A)) / entropy_A.size(0)+ args.mix_loss_rate * mix_loss+args.lambda_recon_rate *deepm_loss + args.mu * sp_loss
        return new_prediction, loss

    def calculate_objective_deepm(self, X, Y, args,Y_train_lp_iter,isMixLoss = False):
        '''
        calculate the full loss, weighted partial labels, and attention scores
        '''
        if args.isMixLoss:
            isMixLoss = True
        
        Y = Y.reshape(-1)
        Y_prob, A , out_c= self.forward(X, args,isMixLoss)
        Y_prob = torch.clamp(Y_prob, min=1e-5, max=1. - 1e-5)
        Y_prob = F.softmax(Y_prob, dim=1)
        new_prob, loss = self.full_mix_loss_deepm(A, out_c, Y_prob, Y, args,Y_train_lp_iter,isMixLoss)
        return loss, new_prob, A

    def evaluate_objective(self, X, args,isMixLoss = False):
        '''
        model testing
        '''
        if args.isMixLoss:
            isMixLoss = True
        Y_prob, _, _  = self.forward(X, args,isMixLoss)
        Y_prob = F.softmax(Y_prob, dim=1)
        return Y_prob
    
    def full_dual_mix_loss_deepm(self, args,A,out_c, prediction, target, X_recon_iter,aggre_data_iter,Y_P_train_iter,Y_recon_iter,
                                       X_topk_recon_iter,topk_data_iter,Y_P_train_topk_iter,Y_recon_topk_iter, isMixLoss = False):

        Y_candiate = torch.zeros(target.shape).to(device)
        Y_candiate[target > 0] = 1
        prediction_mask = prediction * Y_candiate
        new_prediction = prediction_mask / prediction_mask.sum(dim=1).repeat(prediction_mask.size(1), 1).transpose(0, 1)
        entropy_Y = - target * torch.log(prediction)
        entropy_A = - A * torch.log(A)
        entropy_X_sum = 0 
        entropy_X_top_sum = 0
        mix_loss = 0
        if isMixLoss and args.current_epoch > (args.epochs/2):
            target_max_value = torch.argmax(target).to(device) 
            instance_labels = target_max_value * torch.squeeze(torch.ones(A.size(1),1)).type(torch.LongTensor).to(device) 
            mix_loss = self.weight_criterion(out_c, instance_labels, weights=torch.squeeze(A))
        
        deepm_loss = 0
        if Y_recon_iter is not None:
            Y_recon_iter = torch.from_numpy(Y_recon_iter).float().detach().cuda()
            Y_train_pred_iter = new_prediction.squeeze(0)  # 将形状从 [1, 7] 调整为 [7]
            deepm_loss = F.mse_loss(Y_train_pred_iter, Y_recon_iter)
        
        deepm_loss_topk = 0
        if Y_recon_topk_iter is not None:
            Y_recon_topk_iter = torch.from_numpy(Y_recon_topk_iter).float().detach().cuda()
            Y_pred_np_topk_iter = new_prediction.squeeze(0)  
            deepm_loss_topk = F.mse_loss(Y_pred_np_topk_iter, Y_recon_topk_iter)
        sp_loss = 0    
        if args.current_epoch > (args.epochs/2):        
            idx_candidate = torch.squeeze(torch.nonzero(torch.squeeze(Y_candiate)))
            prob_candidate = torch.squeeze(prediction_mask)[idx_candidate]
            sp_loss = torch.norm(prob_candidate, p=1, dim=0)

        # total loss
        loss = (torch.sum(entropy_Y)) / entropy_Y.size(0) + args.w_entropy_A * (torch.sum(entropy_A)) / entropy_A.size(0)+ args.mix_loss_rate * mix_loss+args.lambda_recon_rate *deepm_loss + args.mu * sp_loss + args.second_lambda_recon_rate * deepm_loss_topk + args.lambda_recon_X_rate * entropy_X_sum + args.lambda_recon_X_topk_rate *entropy_X_top_sum 
        return new_prediction, loss

    def calculate_objective_dual_deepm(self,args,X, Y,
                                       X_recon_iter,aggre_data_iter,Y_P_train_iter,Y_recon_iter,
                                       X_topk_recon_iter,topk_data_iter,Y_P_train_topk_iter,Y_recon_topk_iter,
                                       isMixLoss = False):
        '''
        calculate the full loss, weighted partial labels, and attention scores
        '''
        if args.isMixLoss:
            isMixLoss = True
        
        Y = Y.reshape(-1)
        Y_prob, A , out_c= self.forward(X, args,isMixLoss)
        Y_prob = torch.clamp(Y_prob, min=1e-5, max=1. - 1e-5)
        Y_prob = F.softmax(Y_prob, dim=1)
        new_prob, loss = self.full_dual_mix_loss_deepm(args,A, out_c, Y_prob, Y, X_recon_iter,aggre_data_iter,Y_P_train_iter,Y_recon_iter,
                                       X_topk_recon_iter,topk_data_iter,Y_P_train_topk_iter,Y_recon_topk_iter,isMixLoss)
        return loss, new_prob, A