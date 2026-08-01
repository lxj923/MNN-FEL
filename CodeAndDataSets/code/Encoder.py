import torch
import torch.nn as nn
from Tool import GO_preprocessing
from Tool import net_args

class EncoderFusionLayer(nn.Module):
    def __init__(self, DKG, hidden_dims=None):
        super(EncoderFusionLayer, self).__init__()
        if hidden_dims is None:
            hidden_dims = [2048, 512]

        df_bp, df_mf, df_cc = GO_preprocessing(DKG)
        df_bp = df_bp.long()
        df_mf = df_mf.long()
        df_cc = df_cc.long()

        drugNumber = net_args.ProteinNumber
        tailNumber1 = len(torch.unique(df_bp[:, 1]))
        tailNumber2 = len(torch.unique(df_mf[:, 1]))
        tailNumber3 = len(torch.unique(df_cc[:, 1]))

        self.input_r1 = torch.zeros((drugNumber, tailNumber1), dtype=torch.float32).to('cuda')
        self.input_r2 = torch.zeros((drugNumber, tailNumber2), dtype=torch.float32).to('cuda')
        self.input_r3 = torch.zeros((drugNumber, tailNumber3), dtype=torch.float32).to('cuda')

        for m in df_bp:
            self.input_r1[m[0], m[1]] = 1

        for m in df_mf:
            self.input_r2[m[0], m[1]] = 1

        for m in df_cc:
            self.input_r3[m[0], m[1]] = 1

        self.encoder1 = nn.Sequential(
            nn.Linear(tailNumber1, hidden_dims[0]),
            nn.ReLU(),
            nn.Linear(hidden_dims[0], hidden_dims[1]),
            nn.ReLU(),
            nn.Linear(hidden_dims[1], 32)
        )

        self.encoder2 = nn.Sequential(
            nn.Linear(tailNumber2, 1024),
            nn.ReLU(),
            nn.Linear(1024, hidden_dims[1]),
            nn.ReLU(),
            nn.Linear(hidden_dims[1], 16)
        )

        self.encoder3 = nn.Sequential(
            nn.Linear(tailNumber3, 512),
            nn.ReLU(),
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Linear(256, 16)
        )

        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, arguments):
        embedding1, embedding2, embedding3, X = arguments
        encode1 = self.encoder1(self.input_r1)
        encode2 = self.encoder2(self.input_r2)
        encode3 = self.encoder3(self.input_r3)
        encode = torch.cat([encode1, encode2, encode3], 1)

        return embedding1, embedding2, embedding3, encode, X
