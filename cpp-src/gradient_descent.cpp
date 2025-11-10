#include <bits/stdc++.h>
#define TRAINING_SIZE 10
using namespace std;

// data
vector<float> X(10);
vector<float> t(10);

// Parameters
float w = 2.0f;
float b = 1.0f;

void create_training_data()
{

    for (int i = 0; i < TRAINING_SIZE; ++i)
    {
        X[i] = static_cast<float>(i + 1);
        t[i] = static_cast<float>(0.5 + X[i] * 0.5);
    }
}
float mean_square_error(float f_X, float y)
{
    float e = f_X - y;
    return e * e;
}

float compute_cost(vector<float> &X, vector<float> &t)
{
    // f(x) = w*x + b;
    float x, f_X, error, result = 0.0f;
    for (int i = 0; i < TRAINING_SIZE; ++i)
    {
        x = X[i];
        f_X = w * x + b;
        error = mean_square_error(f_X, t[i]);
        result += error;
    }

    result /= 2 * TRAINING_SIZE;
    return result;
}

float dj_dw(vector<float> &X, vector<float> &t)
{
    float cost = 0.0f;
    float x, y;

    for (int i = 0; i < TRAINING_SIZE; ++i)
    {
        x = X[i];
        y = t[i];
        cost += ((w * x + b) - y) * x;
    }

    return cost / TRAINING_SIZE;
}

float dj_db(vector<float> &X, vector<float> &t)
{
    float cost = 0.0f;
    float x, y;

    for (int i = 0; i < TRAINING_SIZE; ++i)
    {
        x = X[i];
        y = t[i];
        cost += ((w * x + b) - y);
    }

    return cost / TRAINING_SIZE;
}

void gradient_descent(vector<float> &X, vector<float> &t, float alpha, int epochs)
{
    for (int i = 0; i < epochs; ++i)
    {
        float w_temp = w - alpha * dj_dw(X, t);
        float b_temp = b - alpha * dj_db(X, t);

        w = w_temp;
        b = b_temp;
        if (i % 100 == 0)
        {
            cout << "EPOCH " << i + 100 << " W: " << w << " B: " << b << '\n';
            cout << "Cost: " << compute_cost(X, t) << '\n';
        }
    }
}
void predict(float X)
{
    cout << "For X = " << X << " t = " << w * X + b << '\n';
}
int main()
{

    create_training_data();
    cout << "TRAINING DATA: " << '\n';
    for (int i = 0; i < TRAINING_SIZE; ++i)
    {
        cout << X[i] << " -> " << t[i] << '\n';
    }

    int epochs = 1000;
    float learning_rate = 1e-2;

    cout << "TRAINING----------------------->" << '\n';
    gradient_descent(X, t, learning_rate, epochs);

    predict(11.0);
}