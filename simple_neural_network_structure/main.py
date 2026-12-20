import random
import math


def sigmoid(z):
    return 1 / (1 + math.exp(-z))


def sigmoid_derivative(a):
    return a * (1 - a)


# 1. XOR Dataset
xor_data = [
    ([0, 0], 0),
    ([0, 1], 1),
    ([1, 0], 1),
    ([1, 1], 0),
]

# 2. Weights and Biases (Hard-coded)
weight_1 = [
    [random.uniform(-1, 1), random.uniform(-1, 1)],
    [random.uniform(-1, 1), random.uniform(-1, 1)],
]
bias_1 = [0.0, 0.0]

weight_2 = [
    [random.uniform(-1, 1), random.uniform(-1, 1)],
]
bias_2 = [0.0]

hiddenLayer1 = [0.0, 0.0]
outputs = [0.0]

learningRate = 0.5
epochs = 10000

# 3. Check Before Training
print("--- BEFORE TRAINING ---")
for inputs, y in xor_data:
    hiddenLayer1[0] = sigmoid(inputs[0] * weight_1[0][0] + inputs[1] * weight_1[0][1] + bias_1[0])
    hiddenLayer1[1] = sigmoid(inputs[0] * weight_1[1][0] + inputs[1] * weight_1[1][1] + bias_1[1])
    outputs[0] = sigmoid(hiddenLayer1[0] * weight_2[0][0] + hiddenLayer1[1] * weight_2[0][1] + bias_2[0])
    print("Input:", inputs, "Expected:", y, "Got:", round(outputs[0], 4))

# 4. Training Loop
print("\n--- TRAINING ---")
for epoch in range(1, epochs + 1):
    total_loss = 0
    random.shuffle(xor_data)

    for inputs, y in xor_data:
        # Forward Pass
        hiddenLayer1[0] = sigmoid(inputs[0] * weight_1[0][0] + inputs[1] * weight_1[0][1] + bias_1[0])
        hiddenLayer1[1] = sigmoid(inputs[0] * weight_1[1][0] + inputs[1] * weight_1[1][1] + bias_1[1])
        outputs[0] = sigmoid(hiddenLayer1[0] * weight_2[0][0] + hiddenLayer1[1] * weight_2[0][1] + bias_2[0])

        # Loss
        total_loss += (outputs[0] - y) ** 2

        # Backpropagation (Update Layer 1 first, then Layer 2)
        weight_1[0][0] -= learningRate * (2 * (outputs[0] - y)) * sigmoid_derivative(outputs[0]) * weight_2[0][0] * sigmoid_derivative(hiddenLayer1[0]) * inputs[0]
        weight_1[0][1] -= learningRate * (2 * (outputs[0] - y)) * sigmoid_derivative(outputs[0]) * weight_2[0][0] * sigmoid_derivative(hiddenLayer1[0]) * inputs[1]
        bias_1[0]      -= learningRate * (2 * (outputs[0] - y)) * sigmoid_derivative(outputs[0]) * weight_2[0][0] * sigmoid_derivative(hiddenLayer1[0])

        weight_1[1][0] -= learningRate * (2 * (outputs[0] - y)) * sigmoid_derivative(outputs[0]) * weight_2[0][1] * sigmoid_derivative(hiddenLayer1[1]) * inputs[0]
        weight_1[1][1] -= learningRate * (2 * (outputs[0] - y)) * sigmoid_derivative(outputs[0]) * weight_2[0][1] * sigmoid_derivative(hiddenLayer1[1]) * inputs[1]
        bias_1[1]      -= learningRate * (2 * (outputs[0] - y)) * sigmoid_derivative(outputs[0]) * weight_2[0][1] * sigmoid_derivative(hiddenLayer1[1])

        weight_2[0][0] -= learningRate * (2 * (outputs[0] - y)) * sigmoid_derivative(outputs[0]) * hiddenLayer1[0]
        weight_2[0][1] -= learningRate * (2 * (outputs[0] - y)) * sigmoid_derivative(outputs[0]) * hiddenLayer1[1]
        bias_2[0]      -= learningRate * (2 * (outputs[0] - y)) * sigmoid_derivative(outputs[0])

    if epoch % 1000 == 0:
        print("Epoch:", epoch, "Loss:", round(total_loss / 4, 6))

# 5. Check After Training
xor_data.sort()
print("\n--- AFTER TRAINING ---")
for inputs, y in xor_data:
    hiddenLayer1[0] = sigmoid(inputs[0] * weight_1[0][0] + inputs[1] * weight_1[0][1] + bias_1[0])
    hiddenLayer1[1] = sigmoid(inputs[0] * weight_1[1][0] + inputs[1] * weight_1[1][1] + bias_1[1])
    outputs[0] = sigmoid(hiddenLayer1[0] * weight_2[0][0] + hiddenLayer1[1] * weight_2[0][1] + bias_2[0])
    print("Input:", inputs, "Expected:", y, "Got:", round(outputs[0], 4), "Rounded:", round(outputs[0]))
