import torch
import torch.nn as nn

# 하이퍼파라미터
input_size = 8      # 각 시점의 feature 개수
hidden_size = 16    # LSTM hidden 크기
num_layers = 2      # LSTM 층 수
seq_len = 10        # 시퀀스 길이
batch_size = 4

# LSTM 모델 정의
lstm = nn.LSTM(input_size=input_size, hidden_size=hidden_size, num_layers=num_layers, batch_first=True)

# 더미 입력 데이터 (batch, seq_len, input_size)
x = torch.randn(batch_size, seq_len, input_size)

# 초기 hidden, cell state (선택사항)
h0 = torch.zeros(num_layers, batch_size, hidden_size)
c0 = torch.zeros(num_layers, batch_size, hidden_size)

# 순전파
output, (hn, cn) = lstm(x, (h0, c0))

print("입력:", x.shape)       # torch.Size([4, 10, 8])
print("출력:", output.shape)  # torch.Size([4, 10, 16])  → 각 시점의 hidden
print("마지막 hidden:", hn.shape)  # torch.Size([2, 4, 16])