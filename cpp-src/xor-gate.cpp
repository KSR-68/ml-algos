// a ^ b =  (a | b) & ~(a & b) --> (A OR B) AND (A NAND B)
#include <bits/stdc++.h>
#define epochs 5000
using namespace std;

// Truth tables
vector<vector<int>> or_data = {
    {0, 0, 0}, // x1 OR x2
    {0, 1, 1},
    {1, 0, 1},
    {1, 1, 1}
};

vector<vector<int>> and_data = {
    {0, 0, 0}, // x1 AND x2
    {0, 1, 0},
    {1, 0, 0},
    {1, 1, 1}
};

vector<vector<int>> nand_data = {
    {0, 0, 1}, // NOT (x1 AND x2)
    {0, 1, 1},
    {1, 0, 1},
    {1, 1, 0}
};

float rand_f() {
    return (float)rand() / (float)RAND_MAX;
}

float sigmoid(float x) {
    return 1.0f / (1.0f + exp(-x));
}

float gradient(const vector<vector<int>>& data, float w1, float w2, float b, bool flag) {
    float cost = 0.0f;
    for (int i = 0; i < 4; ++i) {
        float x1 = data[i][0];
        float x2 = data[i][1];
        float multiplier = (flag == true ? x1 : x2);
        
        float y = data[i][2];
        float f_X = sigmoid(w1 * x1 + w2 * x2 + b);
        
        cost += 2 * (f_X - y) * f_X * (1 - f_X) * multiplier;
    }
    return cost / 4;
}

// Gradient for bias
float dj_db(const vector<vector<int>>& data, float w1, float w2, float b) {
    float cost = 0.0f;
    for (int i = 0; i < 4; ++i) {
        float x1 = data[i][0];
        float x2 = data[i][1];
        float y = data[i][2];
        float f_X = sigmoid(w1 * x1 + w2 * x2 + b);
        cost += 2 * (f_X - y) * f_X * (1 - f_X);
    }
    return cost / 4;
}

// Compute mean squared error
float compute_cost(const vector<vector<int>>& data, float w1, float w2, float b) {
    float J = 0.0f;
    for (int i = 0; i < 4; ++i) {
        float x1 = data[i][0];
        float x2 = data[i][1];
        float y = data[i][2];
        float f_X = sigmoid(w1 * x1 + w2 * x2 + b);
        float error = f_X - y;
        J += error * error;
    }
    return J / 4;
}

// Train a perceptron for a given truth table
void train(const vector<vector<int>>& data, float &w1, float &w2, float &b, float alpha, const string& gate_name) {
    for (size_t step = 0; step < epochs; ++step) {
        float grad_w1 = gradient(data, w1, w2, b, 1);
        float grad_w2 = gradient(data, w1, w2, b, 0);
        float grad_b = dj_db(data, w1, w2, b);

        w1 -= alpha * grad_w1;
        w2 -= alpha * grad_w2;
        b -= alpha * grad_b;

        if (step % 1000 == 0) {
            cout << gate_name << " EPOCH " << step << '\n';
            cout << "w1: " << w1 << " w2: " << w2 << " b: " << b << '\n';
            cout << "Error: " << compute_cost(data, w1, w2, b) << '\n';
        }
    }
}

// Compute prediction for a given input
float predict(float x1, float x2, float w1, float w2, float b) {
    return sigmoid(w1 * x1 + w2 * x2 + b);
}

int main() {
    srand(time(0));
    float alpha = 0.1; // Learning rate

    // Parameters for OR gate
    float w1_or = rand_f() * 2.0f - 1.0f;
    float w2_or = rand_f() * 2.0f - 1.0f;
    float b_or = rand_f() * 2.0f - 1.0f;

    // Parameters for AND gate
    float w1_and = rand_f() * 2.0f - 1.0f;
    float w2_and = rand_f() * 2.0f - 1.0f;
    float b_and = rand_f() * 2.0f - 1.0f;

    // Parameters for NAND gate
    float w1_nand = rand_f() * 2.0f - 1.0f;
    float w2_nand = rand_f() * 2.0f - 1.0f;
    float b_nand = rand_f() * 2.0f - 1.0f;

    // Train perceptrons
    cout << "Training OR gate...\n";
    train(or_data, w1_or, w2_or, b_or, alpha, "OR");
    cout << "\nTraining AND gate...\n";
    train(and_data, w1_and, w2_and, b_and, alpha, "AND");
    cout << "\nTraining NAND gate...\n";
    train(nand_data, w1_nand, w2_nand, b_nand, alpha, "NAND");

    // Test XOR
    cout << "\nFinal XOR Predictions:\n";
    for (int i = 0; i < 4; ++i) {
        float x1 = or_data[i][0];
        float x2 = or_data[i][1];

        // Compute OR, AND, and NAND outputs
        float or_output = predict(x1, x2, w1_or, w2_or, b_or);
        float and_output = predict(x1, x2, w1_and, w2_and, b_and);
        float nand_output = predict(x1, x2, w1_nand, w2_nand, b_nand);

        // Compute XOR: (OR) AND (NAND)
        float xor_output = (or_output >= 0.5 && nand_output >= 0.5) ? 1.0f : 0.0f;

        cout << (int)x1 << " XOR " << (int)x2 << " -> " << xor_output;
        cout << " (OR: " << or_output << ", AND: " << and_output << ", NAND: " << nand_output << ")\n";
    }

    return 0;
} 