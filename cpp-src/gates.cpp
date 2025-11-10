#include <bits/stdc++.h>
#define epochs 50000
using namespace std;
// Change the table to any Truth Table
vector<vector<int>> input_data = {
    {0, 0, 0}, // x1 <operation> x2 -> target
    {0, 1, 1},
    {1, 0, 1},
    {1, 1, 1}
};

float rand_f()
{
    return (float)rand() / (float)RAND_MAX;
}

float sigmoid(float x)
{
    return 1.f/(1 + exp(-x));
}

float dj_dw1(float &w1, float &w2, float &b)
{
    float cost = 0.0f;
    float x1, x2, y, f_X;

    for (int i = 0; i < 4; ++i)
    {
        x1 = input_data[i][0];
        x2 = input_data[i][1];
        y = input_data[i][2];
        f_X = w1 * x1 + w2 * x2 + b;
        f_X = sigmoid(f_X);
        cost += 2 * (f_X - y) * f_X * (1 - f_X) * x1; //error * error

        
    }

    return cost / 4;
}

float dj_dw2(float &w1, float &w2, float &b)
{
    float cost = 0.0f;
    float x1, x2, y, f_X;

    for (int i = 0; i < 4; ++i)
    {
        x1 = input_data[i][0];
        x2 = input_data[i][1];
        y = input_data[i][2];
        f_X = w1 * x1 + w2 * x2 + b;
        f_X = sigmoid(f_X);
        cost += 2 * (f_X - y) * f_X * (1 - f_X) * x2;
    }

    return cost / 4;
}

float dj_db(float &w1, float &w2, float &b)
{
    float cost = 0.0f;
    float x1, x2, y, f_X;

    for (int i = 0; i < 4; ++i)
    {
        x1 = input_data[i][0];
        x2 = input_data[i][1];
        y = input_data[i][2];
        f_X = w1 * x1 + w2 * x2 + b;
        f_X = sigmoid(f_X);
        cost += 2 * (f_X - y) * f_X * (1 - f_X);
    }

    return cost / 4;
}

float compute_cost(float &w1, float &w2, float &b)
{

    float x1, x2, y;
    float error;
    float J = 0.f;
    for (int i = 0; i < (int)input_data.size(); ++i)
    {
        x1 = input_data[i][0];
        x2 = input_data[i][1];
        y = input_data[i][2];
        float f_X = w1 * x1 + w2 * x2 + b;
        f_X = sigmoid(f_X);
        error = f_X - y;
        J += error * error;
    }

    return J / 4;
}
void train(float &w1, float &w2, float &b, float alpha)
{

    for (size_t step = 0; step < epochs; ++step)
    {
        w1 = w1 - alpha * dj_dw1(w1, w2, b);
        w2 = w2 - alpha * dj_dw2(w1, w2, b);
        b = b - alpha * dj_db(w1, w2, b);

        if (step % 1000 == 0)
        {
            cout << "EPOCH " << step + 1000 << '\n';
            cout << "w1: " << w1 << " " << " w2: " << w2 << " b: " << b << '\n';
            cout << "Error: " << compute_cost(w1, w2, b) << '\n';
        }
    }
}

int main()
{
    srand(time(0));
    // Parameters
    float w1 = rand_f() * 2.f - 1.f;
    float w2 = rand_f() * 2.f - 1.f;
    float b = rand_f() * 2.f - 1.f;

    float alpha = 0.01; // Learning Rate

    train(w1, w2, b, alpha);

    for (int i = 0; i < 4; ++i)
    {
        float x1 = input_data[i][0];
        float x2 = input_data[i][1];
        float prediction = sigmoid(w1 * x1 + w2 * x2 + b);
        cout << (int)x1 << " OR " << int(x2) << " -> " << prediction << '\n';
    }
}