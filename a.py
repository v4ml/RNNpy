import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import matplotlib.pyplot as plt

# ----- 1. 예시 데이터 생성 (sine wave) -----
t = np.linspace(0, 100, 500)
data = np.sin(t)  # 예: sine 파형 예측 문제

seq_length = 20   # 입력 시퀀스 길이
x_data = []
y_data = []

for i in range(len(data) - seq_length):
    x_data.append(data[i:i+seq_length])
    y_data.append(data[i+seq_length])

x_data = np.array(x_data)
y_data = np.array(y_data)

# PyTorch tensor 변환
x = torch.tensor(x_data, dtype=torch.float32).unsqueeze(-1)  # (batch, seq_len, 1)
y = torch.tensor(y_data, dtype=torch.float32).unsqueeze(-1)  # (batch, 1)

# ----- 2. LSTM 모델 정의 -----
class TimeSeriesLSTM(nn.Module):
    def __init__(self, input_size=1, hidden_size=64, num_layers=2, output_size=1):
        super(TimeSeriesLSTM, self).__init__()
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers, batch_first=True)
        self.fc = nn.Linear(hidden_size, output_size)

    def forward(self, x):
        out, _ = self.lstm(x)
        out = out[:, -1, :]  # 마지막 시점만 사용
        out = self.fc(out)
        return out

model = TimeSeriesLSTM()

# ----- 3. 학습 설정 -----
criterion = nn.MSELoss()
optimizer = optim.Adam(model.parameters(), lr=0.01)

# ----- 4. 학습 루프 -----
epochs = 200
for epoch in range(epochs):
    optimizer.zero_grad()
    output = model(x)
    loss = criterion(output, y)
    loss.backward()
    optimizer.step()
    if (epoch + 1) % 20 == 0:
        print(f"Epoch [{epoch+1}/{epochs}], Loss: {loss.item():.6f}")

# ----- 5. 예측 -----
model.eval()
pred = model(x).detach().numpy()

# ----- 6. 결과 시각화 -----
plt.figure(figsize=(10,4))
plt.plot(data, label="True")
plt.plot(range(seq_length, seq_length + len(pred)), pred, label="Predicted")
plt.legend()
plt.show()