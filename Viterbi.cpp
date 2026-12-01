#include <iostream>
#include <vector>
#include <cmath>
#include <algorithm>
#include <numeric>
#include <string>

using namespace std;

// Helper function to select the top K state indices based on dp[s][t]
// Runs in O(N) average time using std::nth_element
vector<int> get_top_k_states(const vector<vector<double>>& dp, int t, int N, int K)
{
    vector<int> indices(N);
    iota(indices.begin(), indices.end(), 0); // Fills with 0, 1, ..., N-1

    if (K >= N) return indices;

    // Partition indices so the K states with highest dp[s][t] are at the front
    nth_element(indices.begin(), indices.begin() + K, indices.end(),
        [&](int a, int b) {
            return dp[a][t] > dp[b][t];
        }
    );

    indices.resize(K);
    return indices;
}

// STANDARD EXACT VITERBI: O(T * N^2)
vector<int> viterbi
(
    const vector<int>& obs,
    const vector<double>& start_prob,
    const vector<vector<double>>& trans_prob,
    const vector<vector<double>>& emit_prob
)
{
    int T = obs.size();
    int N = start_prob.size();
    if (T == 0) return {};

    vector<vector<double>> dp(N, vector<double>(T, -INFINITY));
    vector<vector<int>> backpointer(N, vector<int>(T, 0));

    // 1. Initialization Step (t = 0)
    for (int s = 0; s < N; ++s)
    {
        double sp = start_prob[s] > 0 ? log(start_prob[s]) : -INFINITY;
        double ep = emit_prob[s][obs[0]] > 0 ? log(emit_prob[s][obs[0]]) : -INFINITY;
        dp[s][0] = sp + ep;
    }

    // 2. Recursion Step (t = 1 to T - 1)
    for (int t = 1; t < T; ++t)
    {
        for (int s = 0; s < N; ++s)
        {
            double max_prob = -INFINITY;
            int best_prev_state = 0;
            double ep = emit_prob[s][obs[t]] > 0 ? log(emit_prob[s][obs[t]]) : -INFINITY;

            for (int prev_s = 0; prev_s < N; ++prev_s)
            {
                double tp = trans_prob[prev_s][s] > 0 ? log(trans_prob[prev_s][s]) : -INFINITY;
                double prob = dp[prev_s][t - 1] + tp + ep;

                if (prob > max_prob)
                {
                    max_prob = prob;
                    best_prev_state = prev_s;
                }
            }
            dp[s][t] = max_prob;
            backpointer[s][t] = best_prev_state;
        }
    }

    // 3. Termination Step
    double best_path_prob = -INFINITY;
    int best_final_state = 0;
    for (int s = 0; s < N; ++s)
    {
        if (dp[s][T - 1] > best_path_prob)
        {
            best_path_prob = dp[s][T - 1];
            best_final_state = s;
        }
    }

    // 4. Backtracking
    vector<int> path(T);
    path[T - 1] = best_final_state;
    for (int t = T - 1; t > 0; --t) path[t - 1] = backpointer[path[t]][t];

    return path;
}

// BEAM SEARCH VITERBI: O(T * K * N)
vector<int> viterbi_beam_search
(
    const vector<int>& obs,
    const vector<double>& start_prob,
    const vector<vector<double>>& trans_prob,
    const vector<vector<double>>& emit_prob,
    int K                                    // Beam width (1 <= K <= N)
)
{
    int T = obs.size();
    int N = start_prob.size();
    if (T == 0) return {};

    // Clamp beam width K to valid range [1, N]
    K = max(1, min(K, N));

    vector<vector<double>> dp(N, vector<double>(T, -INFINITY));
    vector<vector<int>> backpointer(N, vector<int>(T, 0));

    // 1. Initialization Step (t = 0)
    for (int s = 0; s < N; ++s) {
        double sp = start_prob[s] > 0 ? log(start_prob[s]) : -INFINITY;
        double ep = emit_prob[s][obs[0]] > 0 ? log(emit_prob[s][obs[0]]) : -INFINITY;
        dp[s][0] = sp + ep;
    }

    // Keep only the top K states from t = 0
    vector<int> active_beam = get_top_k_states(dp, 0, N, K);

    // 2. Recursion Step (t = 1 to T - 1)
    for (int t = 1; t < T; ++t) {
        for (int s = 0; s < N; ++s) {
            double max_prob = -INFINITY;
            int best_prev_state = active_beam[0];
            double ep = emit_prob[s][obs[t]] > 0 ? log(emit_prob[s][obs[t]]) : -INFINITY;

            // KEY DIFFERENCE: Only iterate over the K states in active_beam
            for (int prev_s : active_beam) {
                double tp = trans_prob[prev_s][s] > 0 ? log(trans_prob[prev_s][s]) : -INFINITY;
                double prob = dp[prev_s][t - 1] + tp + ep;

                if (prob > max_prob) {
                    max_prob = prob;
                    best_prev_state = prev_s;
                }
            }
            dp[s][t] = max_prob;
            backpointer[s][t] = best_prev_state;
        }

        // Prune: update active_beam to the top K states for time t
        active_beam = get_top_k_states(dp, t, N, K);
    }

    // 3. Termination Step (only need to check the final active beam)
    double best_path_prob = -INFINITY;
    int best_final_state = active_beam[0];
    for (int s : active_beam) {
        if (dp[s][T - 1] > best_path_prob) {
            best_path_prob = dp[s][T - 1];
            best_final_state = s;
        }
    }

    // 4. Backtracking
    vector<int> path(T);
    path[T - 1] = best_final_state;
    for (int t = T - 1; t > 0; --t) {
        path[t - 1] = backpointer[path[t]][t];
    }

    return path;
}

int main() {
    vector<string> state_names = {"Fair", "Loaded"};
    vector<string> obs_names   = {"1", "2", "3", "4", "5", "6"};

    vector<double> start_prob = {0.8, 0.2};

    vector<vector<double>> trans_prob = {
        {0.90, 0.10},
        {0.25, 0.75}
    };

    // Rows: Fair, Loaded; columns: rolls 1..6
    vector<vector<double>> emit_prob = {
        {1.0/6, 1.0/6, 1.0/6, 1.0/6, 1.0/6, 1.0/6},
        {0.10,  0.10,  0.10,  0.10,  0.10,  0.50}
    };

    // O = (2, 4, 6, 6, 6, 1) -> zero-based indices into obs_names
    vector<int> observations = {1, 3, 5, 5, 5, 0};

    vector<int> exact_path = viterbi(observations, start_prob, trans_prob, emit_prob);
    vector<int> beam_k1    = viterbi_beam_search(observations, start_prob, trans_prob, emit_prob, 1);
    vector<int> beam_k2    = viterbi_beam_search(observations, start_prob, trans_prob, emit_prob, 2);

    cout << "Observations:        ";
    for (int o : observations) cout << obs_names[o] << " ";
    cout << "\n";

    cout << "Exact Viterbi:       ";
    for (int s : exact_path) cout << state_names[s] << " ";
    cout << "\n";

    cout << "Beam Search (K = 1): ";
    for (int s : beam_k1) cout << state_names[s] << " ";
    cout << "\n";

    cout << "Beam Search (K = 2): ";
    for (int s : beam_k2) cout << state_names[s] << " ";
    cout << "\n";

    return 0;
}
