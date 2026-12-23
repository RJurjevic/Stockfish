// Learning routines:
//
// 1) Automatic generation of game records in .bin format
// ? "gensfen" command
//
// 2) Learning evaluation function parameters from the generated .bin files
// ? "learn" command
//
// ? Shuffle in the teacher phase is also an extension of this command.
// Example) "learn shuffle"
//
// 3) Automatic generation of fixed traces
// ? "makebook think" command
// ? implemented in extra/book/book.cpp
//
// 4) Post-station automatic review mode
// ? I will not be involved in the engine because it is a problem that the GUI should assist.
// etc..

#include "learn.h"

#include "autograd.h"
#include "sfen_reader.h"

#include "misc.h"
#include "position.h"
#include "thread.h"
#include "tt.h"
#include "uci.h"
#include "search.h"
#include "timeman.h"

#include "nnue/evaluate_nnue.h"
#include "nnue/evaluate_nnue_learner.h"
#include "nnue/nnue_bucket.h"

#include "syzygy/tbprobe.h"

#include <algorithm>
#include <chrono>
#include <climits>
#include <cmath>    // std::exp(),std::pow(),std::log()
#include <cstring>  // memcpy()
#include <fstream>
#include <iomanip>
#include <limits>
#include <list>
#include <memory>
#include <optional>
#include <random>
#include <regex>
#include <shared_mutex>
#include <sstream>
#include <unordered_set>
#include <iostream>

#if defined (_OPENMP)
#include <omp.h>
#endif

using namespace std;

template <typename T>
T operator +=(std::atomic<T>& x, const T rhs)
{
    T old = x.load(std::memory_order_consume);

    // It is allowed that the value is rewritten from other thread at this timing.
    // The idea that the value is not destroyed is good.
    T desired = old + rhs;
    while (!x.compare_exchange_weak(old, desired, std::memory_order_release, std::memory_order_consume))
        desired = old + rhs;
    return desired;
}
template <typename T>
T operator -= (std::atomic<T>& x, const T rhs) { return x += -rhs; }

namespace Learner
{
    static double winning_probability_coefficient = 1.0 / PawnValueEg / 4.0 * std::log(10.0);

    // Score scale factors. ex) If we set src_score_min_value = 0.0,
    // src_score_max_value = 1.0, dest_score_min_value = 0.0,
    // dest_score_max_value = 10000.0, [0.0, 1.0] will be scaled to [0, 10000].
    static double src_score_min_value = 0.0;
    static double src_score_max_value = 1.0;
    static double dest_score_min_value = 0.0;
    static double dest_score_max_value = 1.0;

    // A constant used in elmo (WCSC27). Adjustment required.
    // Since elmo does not internally divide the expression, the value is different.
    // You can set this value with the learn command.
    // 0.33 is equivalent to the constant (0.5) used in elmo (WCSC27)
    static double elmo_lambda_low = 1.0;
    static double elmo_lambda_high = 1.0;
    static double elmo_lambda_limit = 32000;

    // Using stockfish's WDL with win rate model instead of sigmoid
    static bool use_wdl = false;

    static void append_files_from_dir(
        std::vector<std::string>& filenames,
        const std::string& base_dir,
        const std::string& target_dir,
        bool shuffle)
    {
        string kif_base_dir = Path::combine(base_dir, target_dir);

        sys::path p(kif_base_dir); // Origin of enumeration
        std::for_each(sys::directory_iterator(p), sys::directory_iterator(),
            [&](const sys::path& path) {
                if (sys::is_regular_file(path))
                    filenames.push_back(Path::combine(target_dir, path.filename().generic_string()));
            });

        if (shuffle)
        {
            for (vector<int>::size_type i = 0; i < filenames.size() - 1; i++)
            {
                vector<int>::size_type j = i + rand() % (filenames.size() - i);
                std::swap(filenames[i], filenames[j]);
            }
        }
    }

    static void rebase_files(
        std::vector<std::string>& filenames,
        const std::string& base_dir)
    {
        for (auto& file : filenames)
        {
            file = Path::combine(base_dir, file);
        }
    }

    // Extract the Leela training timestamp in minutes.
    // Expected filename:
    // training-runN-testN-YYYYMMDD-HHMM.binpack
    static std::optional<int64_t> get_leela_timestamp(
        const std::string& filename)
    {
        static const std::regex pattern(
            R"(^training-run[0-9]+-test[0-9]+-([0-9]{4})([0-9]{2})([0-9]{2})-([0-9]{2})([0-9]{2})\.binpack$)");

        const std::string name =
            sys::path(filename).filename().generic_string();

        std::smatch match;

        if (!std::regex_match(name, match, pattern))
            return std::nullopt;

        const int year   = std::stoi(match[1].str());
        const int month  = std::stoi(match[2].str());
        const int day    = std::stoi(match[3].str());
        const int hour   = std::stoi(match[4].str());
        const int minute = std::stoi(match[5].str());

        if (year < 1 || month < 1 || month > 12
            || hour > 23 || minute > 59)
            return std::nullopt;

        const bool leap_year =
            year % 4 == 0
            && (year % 100 != 0 || year % 400 == 0);

        const int days_in_month[] = {
            31, leap_year ? 29 : 28, 31, 30,
            31, 30, 31, 31, 30, 31, 30, 31
        };

        if (day < 1 || day > days_in_month[month - 1])
            return std::nullopt;

        // Number of days in all preceding Gregorian years.
        const int64_t y = year - 1;

        int64_t days =
            365 * y + y / 4 - y / 100 + y / 400;

        for (int m = 1; m < month; ++m)
            days += days_in_month[m - 1];

        days += day - 1;

        return days * 1440 + hour * 60 + minute;
    }

    // Prepare an age-weighted cyclic filename sequence.
    static bool prepare_leela_age_files(
        std::vector<std::string>& filenames,
        int leela_age)
    {
        if (leela_age == 0)
            return true;

        // Maximum theoretical duplication at Leela_age 100.
        static constexpr double max_weight = 4.0;

        struct LeelaFile
        {
            std::string filename;
            int64_t timestamp;
        };

        struct QueueEntry
        {
            size_t file_index;
            double priority;
        };

        std::vector<LeelaFile> files;

        files.reserve(filenames.size());

        for (const auto& filename : filenames)
        {
            const auto timestamp = get_leela_timestamp(filename);

            if (!timestamp.has_value())
                return false;

            files.push_back({ filename, *timestamp });
        }

        if (files.empty())
            return false;

        // Sort the original files from youngest to oldest.
        std::sort(files.begin(), files.end(),
            [](const LeelaFile& a, const LeelaFile& b)
            {
                if (a.timestamp != b.timestamp)
                    return a.timestamp > b.timestamp;

                return a.filename < b.filename;
            });

        const int64_t newest = files.front().timestamp;
        const int64_t oldest = files.back().timestamp;
        const int64_t span = newest - oldest;

        const double strength =
            static_cast<double>(leela_age) / 100.0;

        std::vector<QueueEntry> queue;

        queue.reserve(files.size());

        double cumulative_weight = 0.0;
        size_t allocated = 0;

        for (size_t i = 0; i < files.size(); ++i)
        {
            const double recency =
                span > 0
                ? static_cast<double>(files[i].timestamp - oldest)
                    / static_cast<double>(span)
                : 0.0;

            const double weight =
                std::pow(max_weight, strength * recency);

            // Cumulative residual rounding.
            cumulative_weight += weight;

            const size_t target = static_cast<size_t>(
                std::floor(cumulative_weight + 0.5));

            const size_t occurrences = target - allocated;

            allocated = target;

            // Distribute repeated occurrences throughout the queue.
            for (size_t k = 0; k < occurrences; ++k)
            {
                const double priority =
                    recency - static_cast<double>(k)
                    / static_cast<double>(occurrences);

                queue.push_back({ i, priority });
            }
        }

        // Chronologically preferred ordering of all occurrences.
        std::sort(queue.begin(), queue.end(),
            [](const QueueEntry& a, const QueueEntry& b)
            {
                if (a.priority != b.priority)
                    return a.priority > b.priority;

                return a.file_index < b.file_index;
            });

        filenames.clear();
        filenames.reserve(queue.size());

        for (const auto& entry : queue)
            filenames.push_back(files[entry.file_index].filename);

        return true;
    }

    static double calculate_lambda(double teacher_signal)
    {
        // If the evaluation value in deep search exceeds elmo_lambda_limit
        // then apply elmo_lambda_high instead of elmo_lambda_low.
        const double lambda =
            (std::abs(teacher_signal) >= elmo_lambda_limit)
            ? elmo_lambda_high
            : elmo_lambda_low;

        return lambda;
    }

    // We use our own simple static autograd for automatic
    // differentiation of the loss function. While it works it has it's caveats.
    // To work fast enough it requires memoization and reference semantics.
    // Memoization is mostly opaque to the user and is only per eval basis.
    // As for reference semantics, we cannot copy every node,
    // because we need a way to reuse computation.
    // But we can't really use shared_ptr because of the overhead. That means
    // that we have to ensure all parts of a loss expression are not destroyed
    // before use. When lvalue references are used to construct a node it will
    // store just a reference, it only perform a copy of the rvalue reference arguments.
    // This means that we need some storage for the whole computation tree
    // that keeps the values after function returns and never moves them to
    // a different memory location. This means that we cannot use local
    // variables and just return by value - because there may be dangling references left.
    // We also cannot create a struct with this tree on demand because one cannot
    // use `auto` as a struct members. This is a big issue, and the only way
    // to solve it as of now is to use static thread_local variables and rely on the
    // following assumptions:
    // 1. the expression node must not change for the duration of the program
    //    within a single instance of a function. This is usually not a problem
    //    because almost all information is carried by the type. There is an
    //    exception though, we have ConstantRef and Constant nodes that
    //    do not encode the constants in the type, so it's possible
    //    that these nodes are different on the first call to the function
    //    then later. We MUST ensure that one function is only ever used
    //    for one specific expression.
    // 2. thread_local variables are not expensive. Usually after creation
    //    it only requires a single unsynchronized boolean check and that's
    //    how most compilers implement it.
    //
    // So the general way to do things right now is to use static thread_local
    // variables for all named autograd nodes. Results being nodes should be
    // returned by reference, so that there's no need to copy the returned objects.
    // Parameters being nodes should be taken by lvalue reference if they are
    // used more than once (to enable reference semantics to reuse computation),
    // but they can be rvalues and forward on first use if there's only one use
    // of the node in the scope.
    // We must keep in mind that the node tree created by such a function
    // is never going to change as thread_local variables are initialized
    // on first call. This means that one cannot use one function as a factory
    // for different autograd expression trees.

    template <typename ShallowT, typename TeacherT, typename ResultT, typename LambdaT>
    static auto& cross_entropy_(
        ShallowT& q_,
        TeacherT& p_,
        ResultT& t_,
        LambdaT& lambda_
    )
    {
        using namespace Learner::Autograd::UnivariateStatic;

        constexpr double epsilon = 1e-12;

        static thread_local auto teacher_entropy_ = -(p_ * log(p_ + epsilon) + (1.0 - p_) * log(1.0 - p_ + epsilon));
        static thread_local auto outcome_entropy_ = -(t_ * log(t_ + epsilon) + (1.0 - t_) * log(1.0 - t_ + epsilon));
        static thread_local auto teacher_loss_ = -(p_ * log(q_) + (1.0 - p_) * log(1.0 - q_));
        static thread_local auto outcome_loss_ = -(t_ * log(q_) + (1.0 - t_) * log(1.0 - q_));
        static thread_local auto result_ = lambda_ * teacher_loss_ + (1.0 - lambda_) * outcome_loss_;
        static thread_local auto entropy_ = lambda_ * teacher_entropy_ + (1.0 - lambda_) * outcome_entropy_;
        static thread_local auto cross_entropy_ = result_ - entropy_;

        return cross_entropy_;
    }

    template <typename ValueT>
    static auto& scale_score_(ValueT&& v_)
    {
        using namespace Learner::Autograd::UnivariateStatic;

        // Normalize to [0.0, 1.0].
        static thread_local auto normalized_ =
            (std::forward<ValueT>(v_) - ConstantRef<double>(src_score_min_value))
            / (ConstantRef<double>(src_score_max_value) - ConstantRef<double>(src_score_min_value));

        // Scale to [dest_score_min_value, dest_score_max_value].
        static thread_local auto scaled_ =
            normalized_
            * (ConstantRef<double>(dest_score_max_value) - ConstantRef<double>(dest_score_min_value))
            + ConstantRef<double>(dest_score_min_value);

        return scaled_;
    }

    static Value scale_score(Value v)
    {
        // Normalize to [0.0, 1.0].
        auto normalized =
            ((double)v - src_score_min_value)
            / (src_score_max_value - src_score_min_value);

        // Scale to [dest_score_min_value, dest_score_max_value].
        auto scaled =
            normalized
            * (dest_score_max_value - dest_score_min_value)
            + dest_score_min_value;

        return Value(scaled);
    }

    template <typename ValueT>
    static auto& expected_perf_(ValueT&& v_)
    {
        using namespace Learner::Autograd::UnivariateStatic;

        static thread_local auto perf_ = sigmoid(std::forward<ValueT>(v_) * ConstantRef<double>(winning_probability_coefficient));

        return perf_;
    }

    template <typename ValueT, typename PlyT, typename T = typename ValueT::ValueType>
    static auto& expected_perf_use_wdl_(
        ValueT& v_,
        PlyT&& ply_
    )
    {
        using namespace Learner::Autograd::UnivariateStatic;

        // Coefficients of a 3rd order polynomial fit based on fishtest data
        // for two parameters needed to transform eval to the argument of a
        // logistic function.
        static constexpr T as[] = { -8.24404295, 64.23892342, -95.73056462, 153.86478679 };
        static constexpr T bs[] = { -3.37154371, 28.44489198, -56.67657741,  72.05858751 };

        // The model captures only up to 240 plies, so limit input (and rescale)
        static thread_local auto m_ = std::forward<PlyT>(ply_) / 64.0;

        static thread_local auto a_ = (((as[0] * m_ + as[1]) * m_ + as[2]) * m_) + as[3];
        static thread_local auto b_ = (((bs[0] * m_ + bs[1]) * m_ + bs[2]) * m_) + bs[3];

        // Return win rate in per mille
        static thread_local auto sv_ = (v_ - a_) / b_;
        static thread_local auto svn_ = (-v_ - a_) / b_;

        static thread_local auto win_pct_ = sigmoid(sv_);
        static thread_local auto loss_pct_ = sigmoid(svn_);

        static thread_local auto draw_pct_ = 1.0 - win_pct_ - loss_pct_;

        static thread_local auto perf_ = win_pct_ + draw_pct_ * 0.5;

        return perf_;
    }

    static double expected_perf_use_wdl(
        Value v,
        int ply
    )
    {
        // Coefficients of a 3rd order polynomial fit based on fishtest data
        // for two parameters needed to transform eval to the argument of a
        // logistic function.
        static constexpr double as[] = { -8.24404295, 64.23892342, -95.73056462, 153.86478679 };
        static constexpr double bs[] = { -3.37154371, 28.44489198, -56.67657741,  72.05858751 };

        // The model captures only up to 240 plies, so limit input (and rescale)
        auto m = ply / 64.0;

        auto a = (((as[0] * m + as[1]) * m + as[2]) * m) + as[3];
        auto b = (((bs[0] * m + bs[1]) * m + bs[2]) * m) + bs[3];

        // Return win rate in per mille
        auto sv = ((double)v - a) / b;
        auto svn = ((double)-v - a) / b;

        auto win_pct = Math::sigmoid(sv);
        auto loss_pct = Math::sigmoid(svn);

        auto draw_pct = 1.0 - win_pct - loss_pct;

        auto perf = win_pct + draw_pct * 0.5;

        return perf;
    }

    [[maybe_unused]] static ValueWithGrad<double> get_loss_noob(
        Value shallow, Value teacher_signal, int result, int /* ply */)
    {
        using namespace Learner::Autograd::UnivariateStatic;

        static thread_local auto q_ = VariableParameter<double, 0>{};
        static thread_local auto p_ = ConstantParameter<double, 1>{};
        static thread_local auto loss_ = pow(q_ - p_, 2.0) * (1.0 / (2400.0 * 2.0 * 600.0));

        auto args = std::tuple(
            (double)shallow,
            (double)teacher_signal,
            (double)result,
            calculate_lambda(teacher_signal)
        );

        return loss_.eval(args);
    }

    static auto& get_loss_cross_entropy_()
    {
        using namespace Learner::Autograd::UnivariateStatic;

        static thread_local auto& q_ = expected_perf_(VariableParameter<double, 0>{});
        static thread_local auto& p_ = expected_perf_(scale_score_(ConstantParameter<double, 1>{}));
        static thread_local auto t_ = (ConstantParameter<double, 2>{} + 1.0) * 0.5;
        static thread_local auto lambda_ = ConstantParameter<double, 3>{};
        static thread_local auto& loss_ = cross_entropy_(q_, p_, t_, lambda_);

        return loss_;
    }

    static auto get_loss_cross_entropy_args(
        Value shallow, Value teacher_signal, int result)
    {
        return std::tuple(
            (double)shallow,
            (double)teacher_signal,
            (double)result,
            calculate_lambda(teacher_signal)
        );
    }

    static ValueWithGrad<double> get_loss_cross_entropy(
        Value shallow, Value teacher_signal, int result, int /* ply */)
    {
        using namespace Learner::Autograd::UnivariateStatic;

        static thread_local auto& loss_ = get_loss_cross_entropy_();

        auto args = get_loss_cross_entropy_args(shallow, teacher_signal, result);

        return loss_.eval(args);
    }

    static ValueWithGrad<double> get_loss_cross_entropy_no_grad(
        Value shallow, Value teacher_signal, int result, int /* ply */)
    {
        using namespace Learner::Autograd::UnivariateStatic;

        static thread_local auto& loss_ = get_loss_cross_entropy_();

        auto args = get_loss_cross_entropy_args(shallow, teacher_signal, result);

        return { loss_.value(args), 0.0 };
    }

    static auto& get_loss_cross_entropy_use_wdl_()
    {
        using namespace Learner::Autograd::UnivariateStatic;

        static thread_local auto ply_ = ConstantParameter<double, 4>{};
        static thread_local auto shallow_ = VariableParameter<double, 0>{};
        static thread_local auto& q_ = expected_perf_use_wdl_(shallow_, ply_);
        // We could do just this but MSVC crashes with an internal compiler error :(
        // static thread_local auto& scaled_teacher_ = scale_score_(ConstantParameter<double, 1>{});
        // static thread_local auto& p_ = expected_perf_use_wdl_(scaled_teacher_, ply_);
        static thread_local auto p_ = ConstantParameter<double, 1>{};
        static thread_local auto t_ = (ConstantParameter<double, 2>{} + 1.0) * 0.5;
        static thread_local auto lambda_ = ConstantParameter<double, 3>{};
        static thread_local auto& loss_ = cross_entropy_(q_, p_, t_, lambda_);

        return loss_;
    }

    static auto get_loss_cross_entropy_use_wdl_args(
        Value shallow, Value teacher_signal, int result, int ply)
    {
        return std::tuple(
            (double)shallow,
            // This is required because otherwise MSVC crashes :(
            expected_perf_use_wdl(scale_score(teacher_signal), ply),
            (double)result,
            calculate_lambda(teacher_signal),
            (double)std::min(240, ply)
        );
    }

    static ValueWithGrad<double> get_loss_cross_entropy_use_wdl(
        Value shallow, Value teacher_signal, int result, int ply)
    {
        using namespace Learner::Autograd::UnivariateStatic;

        static thread_local auto& loss_ = get_loss_cross_entropy_use_wdl_();

        auto args = get_loss_cross_entropy_use_wdl_args(shallow, teacher_signal, result, ply);

        return loss_.eval(args);
    }

    static ValueWithGrad<double> get_loss_cross_entropy_use_wdl_no_grad(
        Value shallow, Value teacher_signal, int result, int ply)
    {
        using namespace Learner::Autograd::UnivariateStatic;

        static thread_local auto& loss_ = get_loss_cross_entropy_use_wdl_();

        auto args = get_loss_cross_entropy_use_wdl_args(shallow, teacher_signal, result, ply);

        return { loss_.value(args), 0.0 };
    }

    static auto get_loss(Value shallow, Value teacher_signal, int result, int ply)
    {
        using namespace Learner::Autograd::UnivariateStatic;

        if (use_wdl)
        {
            return get_loss_cross_entropy_use_wdl(shallow, teacher_signal, result, ply);
        }
        else
        {
            return get_loss_cross_entropy(shallow, teacher_signal, result, ply);
        }
    }

    static auto get_loss_no_grad(Value shallow, Value teacher_signal, int result, int ply)
    {
        using namespace Learner::Autograd::UnivariateStatic;

        if (use_wdl)
        {
            return get_loss_cross_entropy_use_wdl_no_grad(shallow, teacher_signal, result, ply);
        }
        else
        {
            return get_loss_cross_entropy_no_grad(shallow, teacher_signal, result, ply);
        }
    }

    [[maybe_unused]] static auto get_loss(
        Value teacher_signal,
        Value shallow,
        const PackedSfenValue& psv)
    {
        return get_loss(shallow, teacher_signal, psv.game_result, psv.gamePly);
    }

    static auto get_loss_no_grad(
        Value teacher_signal,
        Value shallow,
        const PackedSfenValue& psv)
    {
        return get_loss_no_grad(shallow, teacher_signal, psv.game_result, psv.gamePly);
    }

    // Class to generate sfen with multiple threads
    struct LearnerThink
    {
        struct Params
        {
            // Mini batch size size. Be sure to set it on the side that uses this class.
            uint64_t mini_batch_size = LEARN_MINI_BATCH_SIZE;

            // NNUE mini batch size
            double nn_batch_size_precise = 120.0;
            uint64_t nn_batch_size = 120;
            uint64_t nn_batch_size_min = 30;
            bool nn_batch_size_variable = false;

            // NNUE validation size
            uint64_t nn_mse_size = 2000;

            // Option to exclude early stage from learning
            int reduction_gameply = 1;

            // If the absolute value of the evaluation value of the deep search
            // of the teacher phase exceeds this value, discard the teacher phase.
            int eval_limit = 32000;

            // Flag whether to dig a folder each time the evaluation function is saved.
            // If true, do not dig the folder.
            bool save_only_once = false;

            bool shuffle = true;

            // Leela training data recency preference (0 = disabled).
            int leela_age = 0;

            bool verbose = false;

            double newbob_decay = 0.5;
            double decay_step = 1.0;
            int newbob_num_trials = 4;
            uint64_t auto_lr_drop = 0;

            std::string best_nn_directory;

            uint64_t eval_save_interval = LEARN_EVAL_SAVE_INTERVAL;
            uint64_t loss_output_interval = 1'000'000;

            size_t sfen_read_size = SfenReader::DEFAULT_SFEN_READ_SIZE;
            size_t thread_buffer_size = SfenReader::DEFAULT_THREAD_BUFFER_SIZE;

            bool use_draw_games_in_training = true;
            bool use_draw_games_in_validation = true;
            bool skip_duplicated_positions_in_training = true;

            bool assume_quiet = false;
            bool use_pure_net_eval = false;
            bool smart_fen_skipping = false;

            int shallow_search_depth = 1;

            int quiescence_threshold = 30;
            int pvwalk_search_depth = 0;

            double learning_rate = 1.0;
            double learning_rate_min = 0.0;
            uint64_t lr_warmup_epochs = 0;
            double lr_warmup_start = 0.0;
            double max_grad = 1.0;

            string validation_set_file_name;
            string seed;

            std::vector<std::string> filenames;

            uint64_t num_threads;

            void enforce_constraints()
            {
                num_threads = Options["Threads"];

                if (loss_output_interval == 0)
                {
                    loss_output_interval = LEARN_RMSE_OUTPUT_INTERVAL * mini_batch_size;
                }

                // If reduction_gameply is set to 0, rand(0) will be divided by 0, so correct it to 1.
                reduction_gameply = max(reduction_gameply, 1);

                if (newbob_decay != 1.0 && !Options["SkipLoadingEval"]) {
                    // Save the current net to [EvalSaveDir]\original.
                    Eval::NNUE::save_eval("original");

                    // Set the folder above to best_nn_directory so that the trainer can
                    // resotre the network parameters from the original net file.
                    best_nn_directory =
                        Path::combine(Options["EvalSaveDir"], "original");
                }
            }
        };

        // Number of phases used for calculation such as mse
        // mini-batch size = 1M is standard, so 0.2% of that should be negligible in terms of time.
        // Since search() is performed with depth = 1 in calculation of
        // move match rate, simple comparison is not possible...
        uint64_t sfen_for_mse_size = 2000;

        LearnerThink(const Params& prm) :
            params(prm),
            prng(prm.seed),
            sr(
                prm.filenames,
                prm.shuffle,
                SfenReaderMode::Cyclic,
                prm.num_threads,
                std::to_string(prng.next_random_seed()),
                prm.sfen_read_size,
                prm.thread_buffer_size),
            warmup_peak_learning_rate(prm.learning_rate),
            learn_loss_sum{}
        {
            if (params.lr_warmup_epochs > 0)
                params.learning_rate = params.lr_warmup_start;
            save_count = 0;
            loss_output_count = 0;
            last_lr_drop = 0;
            best_loss = std::numeric_limits<double>::infinity();
            latest_loss_sum = 0.0;
            latest_loss_count = 0;
            total_done = 0;
            trials = params.newbob_num_trials;
            // Initialize new counters
            pvwalk_count = 0;
            total_count = 0;
            pvwalk_ply_sum = 0;
            pvwalk_ply_min = UINT32_MAX;
            pvwalk_ply_max = 0;
            selected_bucket0_count = 0;
            selected_bucket1_count = 0;
            selected_bucket2_count = 0;
            selected_bucket3_count = 0;
        }

        void learn(uint64_t epochs);

    private:
        static void set_learning_search_limits();

        void learn_worker(Thread& th, std::atomic<uint64_t>& counter, uint64_t limit);

        void update_weights(const PSVector& psv, uint64_t epoch);

        void calc_loss(const PSVector& psv, uint64_t epoch, int shallow_search_depth, bool smart_fen_skipping, bool assume_quiet, bool use_pure_net_eval, int quiescence_threshold, int pvwalk_search_depth);

        void calc_loss_worker(
            Thread& th,
            std::atomic<uint64_t>& counter,
            const PSVector& psv,
            Loss& test_loss_sum,
            atomic<double>& sum_norm,
            bool smart_fen_skipping,
            int shallow_search_depth,
            atomic<int>& fen_skipping_count,
            atomic<int>& move_accord_count,
            bool assume_quiet,
            bool use_pure_net_eval,
            int quiescence_threshold,
            int pvwalk_search_depth
        );

        Value get_shallow_value(Position& pos);

        bool check_progress();

        // save merit function parameters to a file
        bool save(uint64_t epoch, bool is_final = false);

        Params params;

        PRNG prng;

        // sfen reader
        SfenReader sr;

        uint64_t save_count;
        uint64_t loss_output_count;

        std::atomic<bool> stop_flag;

        uint64_t total_done;

        std::atomic<uint64_t> pvwalk_count{0};
        std::atomic<uint64_t> total_count{0};
        std::atomic<uint64_t> pvwalk_ply_sum{0};
        std::atomic<uint32_t> pvwalk_ply_min{UINT32_MAX};
        std::atomic<uint32_t> pvwalk_ply_max{0};

        std::atomic<uint64_t> selected_bucket0_count{0};
        std::atomic<uint64_t> selected_bucket1_count{0};
        std::atomic<uint64_t> selected_bucket2_count{0};
        std::atomic<uint64_t> selected_bucket3_count{0};

        uint64_t last_lr_drop;
        double best_loss;
        double latest_loss_sum;
        uint64_t latest_loss_count;

        int trials;

        // Configured peak learning rate, preserved while learning_rate
        // is temporarily changed during warmup.
        double warmup_peak_learning_rate;

        // For calculation of learning data loss
        Loss learn_loss_sum;
    };

    void LearnerThink::set_learning_search_limits()
    {
        Threads.main()->ponder = false;

        // About Search::Limits
        // Be careful because this member variable is global and affects other threads.
        auto& limits = Search::Limits;

        limits.startTime = now();

        // Make the search equivalent to the "go infinite" command. (Because it is troublesome if time management is done)
        limits.infinite = true;

        // Since PV is an obstacle when displayed, erase it.
        limits.silent = true;

        // If you use this, it will be compared with the accumulated nodes of each thread. Therefore, do not use it.
        limits.nodes = 0;

        // depth is also processed by the one passed as an argument of Learner::search().
        limits.depth = 0;
    }

    void LearnerThink::learn(uint64_t epochs)
    {
#if defined(_OPENMP)
        omp_set_num_threads((int)Options["Threads"]);
#endif

        set_learning_search_limits();

        Eval::NNUE::verify_any_net_loaded();

        sfen_for_mse_size = params.nn_mse_size;

        const PSVector sfen_for_mse =
            params.validation_set_file_name.empty()
            ? sr.read_for_mse(sfen_for_mse_size)
            : sr.read_validation_set(
                params.validation_set_file_name,
                params.eval_limit,
                params.use_draw_games_in_validation);

        if (params.validation_set_file_name.empty()
            && sfen_for_mse.size() != sfen_for_mse_size)
        {
            auto out = sync_region_cout.new_region();
            out
                << "INFO (learn): Error reading sfen_for_mse. Read " << sfen_for_mse.size()
                << " out of " << sfen_for_mse_size << '\n';

            return;
        }

        if (params.newbob_decay != 1.0)
        {
            calc_loss(
                sfen_for_mse,
                0,
                params.shallow_search_depth,
                params.smart_fen_skipping,
                params.assume_quiet,
                params.use_pure_net_eval,
                params.quiescence_threshold,
                params.pvwalk_search_depth);

            if (params.lr_warmup_epochs == 0)
            {
                // Legacy behaviour: epoch-0 validation establishes
                // the initial NewBob baseline.
                best_loss = latest_loss_sum / latest_loss_count;
                latest_loss_sum = 0.0;
                latest_loss_count = 0;

                auto out = sync_region_cout.new_region();
                out << "INFO (learn): initial loss = " << best_loss << endl;
            }
            else
            {
                // During warmup validation is informational only.
                // The first eligible validation at/after warmup completion
                // will establish the NewBob baseline.
                latest_loss_sum = 0.0;
                latest_loss_count = 0;

                auto out = sync_region_cout.new_region();
                out << "INFO (learn): NewBob baseline deferred until LR warmup completes." << endl;
            }
        }

        stop_flag = false;

        for(uint64_t epoch = 1; epoch <= epochs; ++epoch)
        {
            std::atomic<uint64_t> counter{0};

            Threads.execute_with_workers([this, &counter](auto& th){
                learn_worker(th, counter, params.mini_batch_size);
            });

            total_done += params.mini_batch_size;

            Threads.wait_for_workers_finished();

            if (stop_flag)
                break;

            update_weights(sfen_for_mse, epoch);

            if (stop_flag)
                break;
        }

        Eval::NNUE::finalize_net();

        save(0, true);
    }

    void LearnerThink::learn_worker(Thread& th, std::atomic<uint64_t>& counter, uint64_t limit)
    {
        const auto thread_id = th.thread_idx();
        auto& pos = th.rootPos;

        std::vector<StateInfo, AlignedAllocator<StateInfo>> state(MAX_PLY);

        while(!stop_flag)
        {
            const auto iter = counter.fetch_add(1);
            if (iter >= limit)
                break;

            PackedSfenValue ps;

        RETRY_READ:;

            if (!sr.read_to_thread_buffer(thread_id, ps))
            {
                // If we ran out of data we stop completely
                // because there's nothing left to do.
                stop_flag = true;
                break;
            }

            if (params.eval_limit < abs(ps.score))
                goto RETRY_READ;

            if (!params.use_draw_games_in_training && ps.game_result == 0)
                goto RETRY_READ;

            // Skip over the opening phase
            if (ps.gamePly < prng.rand(params.reduction_gameply))
                goto RETRY_READ;

            StateInfo si;
            if (pos.set_from_packed_sfen(ps.sfen, &si, &th) != 0)
            {
                // Malformed sfen
                auto out = sync_region_cout.new_region();
                out << "ERROR: illigal packed sfen = " << pos.fen() << endl;
                goto RETRY_READ;
            }

            const auto rootColor = pos.side_to_move();

            // Ensure that the move from the dataset (Leela's best move) is legal in the current position
            // If the move is invalid, skip this position and retry with a new one.
            if (!pos.pseudo_legal((Move)ps.move) || !pos.legal((Move)ps.move))
            {
                goto RETRY_READ;
            }

            // Skip root positions where the side to move is already in check.
            // The training path below compares ordinary static evaluation with qsearch,
            // and that heuristic is intended for non-check roots rather than forced evasions.
            if (pos.checkers())
                goto RETRY_READ;

            // If smart FEN skipping is enabled, ignore positions where a capture, promotion, or check occurs
            if (params.smart_fen_skipping)
            {
                if (pos.capture_or_promotion((Move)ps.move) || pos.checkers())
                    goto RETRY_READ;
            }

            // Perform adaptive PV-walk search unless positions are assumed quiet
            if (!params.assume_quiet)
            {
                // Evaluate the position using the selected evaluation mode
                // This gives a static evaluation before PV-walk search
                Value val;
                if (params.use_pure_net_eval)
                    val = Eval::evaluate(pos);  // Pure NNUE evaluation
                else
                    val = Eval::evaluate_hybrid(pos);  // Hybrid evaluation
                // Perform the selected PV-walk search from the root position
                ValueAndPV res;
                if (params.pvwalk_search_depth > 0)
                    res = Search::search(pos, params.pvwalk_search_depth);  // Pure NNUE shallow search
                else if (params.use_pure_net_eval)
                    res = Search::qsearch(pos);  // Pure NNUE qsearch
                else
                    res = Search::qsearch_hybrid(pos);  // Hybrid qsearch
                const auto [valq, pv] = res;
                // PV-walk only when the search improves on the static eval (side-to-move POV),
                // indicating a likely non-quiet position with tactical opportunities.
                if (!pv.empty() && (valq - val > params.quiescence_threshold))
                {
                    int ply = 0;
                    // Apply moves along the search PV towards a quieter position
                    for (auto m : pv)
                    {
                        pos.do_move(m, state[ply++]);
                    }
                    // Increment PV-walk counters
                    pvwalk_count.fetch_add(1, std::memory_order_relaxed);
                    const uint32_t pvlen = (uint32_t)pv.size();
                    pvwalk_ply_sum.fetch_add(pvlen, std::memory_order_relaxed);
                    // min (CAS loop)
                    uint32_t cur_min = pvwalk_ply_min.load(std::memory_order_relaxed);
                    while (pvlen < cur_min &&
                           !pvwalk_ply_min.compare_exchange_weak(cur_min, pvlen,
                               std::memory_order_relaxed, std::memory_order_relaxed)) {}
                    // max (CAS loop)
                    uint32_t cur_max = pvwalk_ply_max.load(std::memory_order_relaxed);
                    while (pvlen > cur_max &&
                           !pvwalk_ply_max.compare_exchange_weak(cur_max, pvlen,
                               std::memory_order_relaxed, std::memory_order_relaxed)) {}
                }
            }

            // Ensure the position being trained on is not a terminal position (no legal moves)
            // If there are no legal moves, retry with a new position
            if (MoveList<LEGAL>(pos).size() == 0)
                goto RETRY_READ;

            const Color trainColor = pos.side_to_move();
            const int sign = (trainColor == rootColor) ? 1 : -1;

            // don't mutate ps if you don't want to; make a copy
            PackedSfenValue ps2 = ps;
            ps2.score = sign * ps.score;

            // Increment selected-bucket counters for progress reporting.
            // Eval::NNUE::add_example() stores the same bucket rule on the
            // training example used by the bucketed-tail trainer.
            const int selected_bucket = Eval::NNUE::get_nnue_bucket(pos);
            switch (selected_bucket)
            {
            case 0:
                selected_bucket0_count.fetch_add(1, std::memory_order_relaxed);
                break;
            case 1:
                selected_bucket1_count.fetch_add(1, std::memory_order_relaxed);
                break;
            case 2:
                selected_bucket2_count.fetch_add(1, std::memory_order_relaxed);
                break;
            case 3:
                selected_bucket3_count.fetch_add(1, std::memory_order_relaxed);
                break;
            }

            // Increment total counter
            total_count.fetch_add(1, std::memory_order_relaxed);

            // add example using trainColor (so e.sign will be +1)
            const Value shallow_value = Eval::evaluate(pos);
            Eval::NNUE::add_example(pos, trainColor, shallow_value, ps2, 1.0);
        }
    }

    void LearnerThink::update_weights(const PSVector& psv, uint64_t epoch)
    {
        // Optional linear learning-rate warmup.
        // lr_warmup_epochs == 0 preserves the legacy behaviour exactly.
        if (params.lr_warmup_epochs > 0
            && epoch <= params.lr_warmup_epochs)
        {
            const double warmup_fraction =
                static_cast<double>(epoch)
                / static_cast<double>(params.lr_warmup_epochs);

            params.learning_rate =
                params.lr_warmup_start
                + (warmup_peak_learning_rate - params.lr_warmup_start)
                * warmup_fraction;
        }

        // I'm not sure this fencing is correct. But either way there
        // should be no real issues happening since
        // the read/write phases are isolated.
        atomic_thread_fence(memory_order_seq_cst);
        learn_loss_sum += Eval::NNUE::update_parameters(
            Threads, epoch, params.verbose, params.learning_rate, params.max_grad, get_loss);
        atomic_thread_fence(memory_order_seq_cst);

        if (++save_count * params.mini_batch_size >= params.eval_save_interval)
        {
            save_count = 0;

            const bool converged = save(epoch);
            if (converged)
            {
                stop_flag = true;
                return;
            }
        }

        if (++loss_output_count * params.mini_batch_size >= params.loss_output_interval)
        {
            loss_output_count = 0;

            // loss calculation
            calc_loss(psv, epoch, params.shallow_search_depth, params.smart_fen_skipping, params.assume_quiet, params.use_pure_net_eval, params.quiescence_threshold, params.pvwalk_search_depth);

            Eval::NNUE::check_health();
        }
    }

    void LearnerThink::calc_loss(const PSVector& psv, uint64_t epoch, int shallow_search_depth, bool smart_fen_skipping, bool assume_quiet, bool use_pure_net_eval, int quiescence_threshold, int pvwalk_search_depth)
    {
        TT.new_search();
        TimePoint elapsed = now() - Search::Limits.startTime + 1;

        auto out = sync_region_cout.new_region();

        out << "\n";
        out << "PROGRESS (calc_loss): " << now_string()
             << ", " << total_done << " sfens"
             << ", " << total_done * 1000 / elapsed  << " sfens/second"
             << ", epoch " << epoch
             << endl;

        out << "  - learning rate          = " << params.learning_rate << endl;
        out << "  - learning rate min      = " << params.learning_rate_min << endl;

        // Calculate quiescence percentage
        uint64_t total_positions = total_count.load(std::memory_order_relaxed);
        uint64_t pvwalk_positions = pvwalk_count.load(std::memory_order_relaxed);
        double pvwalk_percentage = (total_positions > 0) ? (pvwalk_positions * 100.0 / total_positions) : 0.0;
        // PV-walk ply stats (only meaningful when pvwalk_positions > 0)
        uint64_t pvwalk_ply_total = pvwalk_ply_sum.load(std::memory_order_relaxed);
        double pvwalk_avg_ply = (pvwalk_positions > 0) ? (double)pvwalk_ply_total / (double)pvwalk_positions : 0.0;
        uint32_t pvwalk_min_ply = pvwalk_ply_min.load(std::memory_order_relaxed);
        uint32_t pvwalk_max_ply = pvwalk_ply_max.load(std::memory_order_relaxed);
        // If no pvwalk happened yet, avoid printing UINT32_MAX as "min"
        if (pvwalk_positions == 0)
            pvwalk_min_ply = 0;

        // Output the counts and percentages
        out << "  - total positions        = " << total_positions << endl;
        out << "  - pvwalk positions       = " << pvwalk_positions << endl;
        out << "  - pvwalk percentage      = " << pvwalk_percentage << "%" << endl;
        out << "  - pvwalk avg plies       = " << pvwalk_avg_ply << endl;
        out << "  - pvwalk min plies       = " << pvwalk_min_ply << endl;
        out << "  - pvwalk max plies       = " << pvwalk_max_ply << endl;

        // Output bucket counts and types
        const uint64_t cb0 = selected_bucket0_count.load(std::memory_order_relaxed);
        const uint64_t cb1 = selected_bucket1_count.load(std::memory_order_relaxed);
        const uint64_t cb2 = selected_bucket2_count.load(std::memory_order_relaxed);
        const uint64_t cb3 = selected_bucket3_count.load(std::memory_order_relaxed);
        const uint64_t cb_total = cb0 + cb1 + cb2 + cb3;
        auto pct = [](uint64_t n, uint64_t total) {
            return total > 0 ? (n * 100.0 / total) : 0.0;
        };
        out << "  - selected bucket 0      = " << cb0
            << " (" << pct(cb0, cb_total) << "%) balanced high-material non-endgame" << endl;
        out << "  - selected bucket 1      = " << cb1
            << " (" << pct(cb1, cb_total) << "%) balanced reduced-material non-endgame" << endl;
        out << "  - selected bucket 2      = " << cb2
            << " (" << pct(cb2, cb_total) << "%) materially imbalanced non-endgame" << endl;
        out << "  - selected bucket 3      = " << cb3
            << " (" << pct(cb3, cb_total) << "%) reduced-material / endgame-like" << endl;

        // For calculation of verification data loss
        Loss test_loss_sum{};

        // norm for learning
        atomic<double> sum_norm{0.0};

        // The number of times the pv first move of deep
        // search matches the pv first move of search(1).
        atomic<int> move_accord_count{0};

        atomic<int> fen_skipping_count{0};

        auto mainThread = Threads.main();
        mainThread->execute_with_worker([&out](auto& th){
            auto& pos = th.rootPos;
            StateInfo si;
            pos.set(StartFEN, false, &si, &th);
            out << "  - startpos eval          = " << Eval::evaluate(pos) << endl;
        });
        mainThread->wait_for_worker_finished();

        // The number of tasks to do.
        atomic<uint64_t> counter{0};
        Threads.execute_with_workers([&](auto& th){
            calc_loss_worker(
                th,
                counter,
                psv,
                test_loss_sum,
                sum_norm,
                smart_fen_skipping,
                shallow_search_depth,
                fen_skipping_count,
                move_accord_count,
                assume_quiet,
                use_pure_net_eval,
                quiescence_threshold,
                pvwalk_search_depth
            );
        });
        Threads.wait_for_workers_finished();

        uint64_t psv_size = psv.size() - fen_skipping_count;

        // Before warmup completion validation is informational only.
        // At the final warmup epoch (or the first validation afterwards),
        // validation starts contributing to NewBob again.
        if (params.lr_warmup_epochs == 0
            || epoch >= params.lr_warmup_epochs)
        {
            latest_loss_sum += test_loss_sum.value();
            latest_loss_count += psv_size;
        }

        if (psv_size && test_loss_sum.count() > 0)
        {
            test_loss_sum.print_only_loss("valid", out);

            if (learn_loss_sum.count() > 0)
            {
                learn_loss_sum.print_with_grad("train", out);
            }

            out << "  - norm                   = " << sum_norm << endl;
            out << "  - move accuracy          = " << (move_accord_count * 100.0 / psv_size) << "%" << endl;
        }
        else
        {
            out << "ERROR: psv_size = " << psv_size << " ,  done = " << test_loss_sum.count() << endl;
        }

        test_loss_sum.reset();
        learn_loss_sum.reset();
    }

    void LearnerThink::calc_loss_worker(
        Thread& th,
        std::atomic<uint64_t>& counter,
        const PSVector& psv,
        Loss& test_loss_sum,
        atomic<double>& sum_norm,
        bool smart_fen_skipping,
        int shallow_search_depth,
        atomic<int>& fen_skipping_count,
        atomic<int>& move_accord_count,
        bool assume_quiet,
        bool use_pure_net_eval,
        int quiescence_threshold,
        int pvwalk_search_depth
    )
    {
        Loss local_loss_sum{};
        auto& pos = th.rootPos;

        std::vector<StateInfo, AlignedAllocator<StateInfo>> state(MAX_PLY);

        for(;;)
        {
            const auto task_id = counter.fetch_add(1);
            if (task_id >= psv.size())
            {
                break;
            }

            const auto& ps = psv[task_id];

            StateInfo si;
            if (pos.set_from_packed_sfen(ps.sfen, &si, &th) != 0)
            {
                cout << "Error! : illegal packed sfen " << pos.fen() << endl;
                continue;
            }

            const auto rootColor = pos.side_to_move();

            if (pos.checkers())
            {
				fen_skipping_count++;
				continue;
			}

            if (smart_fen_skipping)
            {
                if (pos.capture_or_promotion((Move)ps.move) || pos.checkers())
                {
                    fen_skipping_count++;
                    continue;
                }
            }

            // Check if the teacher's move (ps.move) is legal in the current position
            if (!pos.pseudo_legal((Move)ps.move) || !pos.legal((Move)ps.move))
            {
                fen_skipping_count++;  // Move is invalid, so we treat this as a skipped position
                continue;  // Skip further processing to save computation
            }

            bool root_move_accord = false;

            // Determine if the teacher's move and the score of the shallow search match
            const auto [value, shallow_pv] = Search::search(pos, shallow_search_depth);
            if (shallow_pv.size() > 0 && (uint16_t)shallow_pv[0] == ps.move)
                root_move_accord = true;

            // Perform adaptive PV-walk search unless positions are assumed quiet
            if (!assume_quiet)
            {
                // Evaluate the position using the selected evaluation mode
                // This gives a static evaluation before PV-walk search
                Value val;
                if (use_pure_net_eval)
                    val = Eval::evaluate(pos);  // Pure NNUE evaluation
                else
                    val = Eval::evaluate_hybrid(pos);  // Hybrid evaluation
                // Perform the selected PV-walk search from the root position
                ValueAndPV res;
                if (pvwalk_search_depth > 0)
                    res = Search::search(pos, pvwalk_search_depth);  // Pure NNUE shallow search
                else if (use_pure_net_eval)
                    res = Search::qsearch(pos);  // Pure NNUE qsearch
                else
                    res = Search::qsearch_hybrid(pos);  // Hybrid qsearch
                const auto [valq, pv] = res;
                // PV-walk only when the search improves on the static eval (side-to-move POV),
                // indicating a likely non-quiet position with tactical opportunities.
                if (!pv.empty() && (valq - val > quiescence_threshold))
                {
                    int ply = 0;
                    // Apply moves along the search PV towards a quieter position
                    for (auto m : pv)
                    {
                        pos.do_move(m, state[ply++]);
                    }
                }
            }

            // Ensure the position being trained on is not a terminal position (no legal moves)
            // If there are no legal moves, retry with a new position
            if (MoveList<LEGAL>(pos).size() == 0)
            {
                fen_skipping_count++;
                continue;
            }

            if (root_move_accord)
                move_accord_count.fetch_add(1, std::memory_order_relaxed);

            const int sign = (pos.side_to_move() == rootColor) ? 1 : -1;
            const Value shallow_value = get_shallow_value(pos);

            PackedSfenValue ps2 = ps;
            ps2.score = sign * ps.score;

            const auto loss = get_loss_no_grad(
                (Value)ps2.score,
                shallow_value,
                ps2);

            local_loss_sum += loss;
            sum_norm += (double)abs(shallow_value);
        }

        test_loss_sum += local_loss_sum;
    }

    Value LearnerThink::get_shallow_value(Position& pos)
    {
        // Evaluation value for shallow search
        // The value of evaluate() may be used, but when calculating loss, learn_cross_entropy and
        // Use qsearch() because it is difficult to compare the values.
        // EvalHash has been disabled in advance. (If not, the same value will be returned every time)
        const auto [_, pv] = Search::qsearch(pos);

        const auto rootColor = pos.side_to_move();

        std::vector<StateInfo, AlignedAllocator<StateInfo>> states(pv.size());
        for (size_t i = 0; i < pv.size(); ++i)
        {
            pos.do_move(pv[i], states[i]);
        }

        const Value shallow_value =
            (rootColor == pos.side_to_move())
            ? Eval::evaluate(pos)
            : -Eval::evaluate(pos);

        for (auto it = pv.rbegin(); it != pv.rend(); ++it)
            pos.undo_move(*it);

        return shallow_value;
    }

    bool LearnerThink::check_progress()
    {
        auto out = sync_region_cout.new_region();

        const double latest_loss = latest_loss_sum / latest_loss_count;
        bool converged = false;
        latest_loss_sum = 0.0;
        latest_loss_count = 0;

        auto drop_lr = [&]() {
            last_lr_drop = total_done;

            int non_improving_trials = std::max(std::max(params.newbob_num_trials - trials, 0), 5);
            double adaptive_decay = params.newbob_decay / std::pow(params.decay_step,
                static_cast<double>(non_improving_trials));
            double learning_rate_new = std::max(params.learning_rate * adaptive_decay, params.learning_rate_min);

            if (learning_rate_new < params.learning_rate) {
                out
                    << "  - reducing learning rate from " << params.learning_rate
                    << " to " << learning_rate_new
                    << " (" << trials << " more trials)" << endl;

                params.learning_rate = learning_rate_new;
            }

            // Optional batch size decay logic
            if (params.nn_batch_size_variable) {

                double nn_batch_size_precise_new = std::max(
                    params.nn_batch_size_precise * adaptive_decay,
                    static_cast<double>(params.nn_batch_size_min)
                );

                if (nn_batch_size_precise_new < params.nn_batch_size_precise) {
                    params.nn_batch_size_precise = nn_batch_size_precise_new;
                }

                uint64_t nn_batch_size_new = static_cast<uint64_t>(std::round(params.nn_batch_size_precise));

                if (nn_batch_size_new < params.nn_batch_size) {
                    out
                        << "  - reducing nn_batch_size from " << params.nn_batch_size
                        << " to " << nn_batch_size_new << endl;

                    params.nn_batch_size = nn_batch_size_new;
                    Eval::NNUE::set_batch_size(nn_batch_size_new);
                }
            }
        };

        auto accept = [&]() {
            out << "  - loss = " << latest_loss << " < best (" << best_loss << "), accepted" << endl;

            best_loss = latest_loss;
            trials = params.newbob_num_trials;
        };

        auto reject = [&]() {
            out << "  - loss = " << latest_loss << " >= best (" << best_loss << "), rejected" << endl;

            --trials;
            if (trials > 0)
            {
                drop_lr();
                return false;
            }
            else
            {
                return true;
            }
        };

        out << "INFO (learning_rate):" << endl;

        if (params.auto_lr_drop)
        {
            accept();

            if (total_done >= last_lr_drop + params.auto_lr_drop)
            {
                drop_lr();
            }
        }
        else if (latest_loss < best_loss)
        {
            accept();
        }
        else
        {
            converged = reject();
        }

        if (converged)
        {
            out << "  - converged" << endl;
        }

        return converged;
    }

    // Write evaluation function file.
    bool LearnerThink::save(uint64_t epoch, bool is_final)
    {
        // Each time you save, change the extension part of the file name like "0","1","2",..
        // (Because I want to compare the winning rate for each evaluation function parameter later)

        bool converged = false;

        if (params.save_only_once)
        {
            // When EVAL_SAVE_ONLY_ONCE is defined,
            // Do not dig a subfolder because I want to save it only once.
            Eval::NNUE::save_eval("");
        }
        else if (is_final)
        {
            Eval::NNUE::save_eval("final");
            converged = true;
        }
        else
        {
            const std::string dir_name = std::to_string(epoch);
            Eval::NNUE::save_eval(dir_name);

            if (params.newbob_decay != 1.0 && latest_loss_count > 0)
            {
                converged = check_progress();
                params.best_nn_directory = Path::combine((std::string)Options["EvalSaveDir"], dir_name);
            }
        }

        return converged;
    }

    // Learning from the generated game record
    void learn(istringstream& is)
    {
        LearnerThink::Params params;

        // Number of epochs
        uint64_t epochs = std::numeric_limits<uint64_t>::max();

        // Game file storage folder (get game file with relative path from here)
        string base_dir;
        string target_dir;

        string nn_options;

        auto out = sync_region_cout.new_region();

        // Assume the filenames are staggered.
        while (true)
        {
            string option;
            is >> option;

            if (option == "")
                break;

            // specify the number of phases of mini-batch
            if (option == "bat")
            {
                is >> params.mini_batch_size;
                params.mini_batch_size *= 10000; // Unit is ten thousand
            }

            // Specify the folder in which the game record is stored and make it the rooting target.
            else if (option == "targetdir") is >> target_dir;
            else if (option == "targetfile")
            {
                std::string filename;
                is >> filename;
                params.filenames.push_back(filename);
            }

            // Specify the number of loops
            else if (option == "epochs") is >> epochs;

            // Game file storage folder (get game file with relative path from here)
            else if (option == "basedir") is >> base_dir;

            // Mini batch size
            else if (option == "batchsize") is >> params.mini_batch_size;

            // learning rate
            else if (option == "lr") is >> params.learning_rate;
            else if (option == "lr_min") is >> params.learning_rate_min;
            else if (option == "lr_warmup_epochs") is >> params.lr_warmup_epochs;
            else if (option == "lr_warmup_start") is >> params.lr_warmup_start;
            else if (option == "max_grad") is >> params.max_grad;

            // Accept also the old option name.
            else if (option == "use_draw_in_training"
                  || option == "use_draw_games_in_training")
                is >> params.use_draw_games_in_training;

            // Accept also the old option name.
            else if (option == "use_draw_in_validation"
                  || option == "use_draw_games_in_validation")
                is >> params.use_draw_games_in_validation;

            // Accept also the old option name.
            else if (option == "use_hash_in_training"
                  || option == "skip_duplicated_positions_in_training")
                is >> params.skip_duplicated_positions_in_training;

            else if (option == "winning_probability_coefficient")
                is >> winning_probability_coefficient;

            // Using WDL with win rate model instead of sigmoid
            else if (option == "use_wdl") is >> use_wdl;


            // LAMBDA
            else if (option == "lambda") is >> elmo_lambda_low;
            else if (option == "lambda2") is >> elmo_lambda_high;
            else if (option == "lambda_limit") is >> elmo_lambda_limit;

            else if (option == "reduction_gameply") is >> params.reduction_gameply;

            else if (option == "eval_limit") is >> params.eval_limit;
            else if (option == "save_only_once") params.save_only_once = true;
            else if (option == "no_shuffle") params.shuffle = false;

            else if (option == "Leela_age")
            {
                if (!(is >> params.leela_age))
                {
                    out << "ERROR: Invalid Leela_age value." << endl;
                    return;
                }
            }

            else if (option == "nn_batch_size") is >> params.nn_batch_size;
            else if (option == "nn_batch_size_min") is >> params.nn_batch_size_min;
            else if (option == "nn_batch_size_variable") params.nn_batch_size_variable = true;

            else if (option == "nn_mse_size") is >> params.nn_mse_size;
            else if (option == "newbob_decay") is >> params.newbob_decay;
            else if (option == "decay_step") is >> params.decay_step;
            else if (option == "newbob_num_trials") is >> params.newbob_num_trials;
            else if (option == "nn_options") is >> nn_options;
            else if (option == "auto_lr_drop") is >> params.auto_lr_drop;

            else if (option == "eval_save_interval") is >> params.eval_save_interval;
            else if (option == "loss_output_interval") is >> params.loss_output_interval;
            else if (option == "validation_set_file_name") is >> params.validation_set_file_name;

            else if (option == "src_score_min_value") is >> src_score_min_value;
            else if (option == "src_score_max_value") is >> src_score_max_value;
            else if (option == "dest_score_min_value") is >> dest_score_min_value;
            else if (option == "dest_score_max_value") is >> dest_score_max_value;

            else if (option == "sfen_read_size") is >> params.sfen_read_size;
            else if (option == "thread_buffer_size") is >> params.thread_buffer_size;

            else if (option == "seed") is >> params.seed;
            else if (option == "set_recommended_uci_options")
            {
                UCI::setoption("Use NNUE", "pure");
                UCI::setoption("MultiPV", "1");
                UCI::setoption("Contempt", "0");
                UCI::setoption("Skill Level", "20");
                UCI::setoption("UCI_Chess960", "false");
                UCI::setoption("UCI_AnalyseMode", "false");
                UCI::setoption("UCI_LimitStrength", "false");
                UCI::setoption("PruneAtShallowDepth", "false");
                UCI::setoption("EnableTranspositionTable", "false");
            }
            else if (option == "verbose") params.verbose = true;
            else if (option == "assume_quiet") params.assume_quiet = true;
            else if (option == "use_pure_net_eval") params.use_pure_net_eval = true;
            else if (option == "smart_fen_skipping") params.smart_fen_skipping = true;

            else if (option == "shallow_search_depth") is >> params.shallow_search_depth;

            else if (option == "quiescence_threshold") is >> params.quiescence_threshold;
            else if (option == "pvwalk_search_depth")
            {
                if (!(is >> params.pvwalk_search_depth))
                {
                    out << "ERROR: Invalid pvwalk_search_depth value." << endl;
                    return;
                }
            }

            else
            {
                out << "INFO: Unknown option: " << option << ". Ignoring.\n";
            }
        }

        if (params.lr_warmup_epochs > 0
            && (params.lr_warmup_start < 0.0
                || params.lr_warmup_start > params.learning_rate))
        {
            out << "ERROR: lr_warmup_start must be between 0 and lr." << endl;
            return;
        }

        if (params.leela_age < 0 || params.leela_age > 100)
        {
            out << "ERROR: Leela_age must be between 0 and 100." << endl;
            return;
        }

        if (params.pvwalk_search_depth < 0 || params.pvwalk_search_depth > 4)
        {
            out << "ERROR: pvwalk_search_depth must be between 0 and 4." << endl;
            return;
        }

        if (params.pvwalk_search_depth > 0 && !params.use_pure_net_eval)
        {
            out << "ERROR: Positive pvwalk_search_depth requires use_pure_net_eval." << endl;
            return;
        }

        if (params.pvwalk_search_depth > 0 && Eval::NNUE::useNNUE != Eval::NNUE::UseNNUEMode::Pure)
        {
            out << "ERROR: Positive pvwalk_search_depth requires Use NNUE set to pure." << endl;
            return;
        }

        params.nn_batch_size_precise = static_cast<double>(params.nn_batch_size);

        out << "INFO: Executing learn command\n";

        // Issue a warning if OpenMP is disabled.
#if !defined(_OPENMP)
        out << "WARNING: OpenMP disabled." << endl;
#endif

        params.enforce_constraints();

        // Right now we only have the individual files.
        // We need to apply base_dir here
        if (!target_dir.empty())
        {
            append_files_from_dir(params.filenames, base_dir, target_dir, params.shuffle);
        }
        rebase_files(params.filenames, base_dir);

        if (params.leela_age > 0)
        {
            const size_t original_file_count = params.filenames.size();

            if (!prepare_leela_age_files(params.filenames, params.leela_age))
            {
                out << "ERROR: Leela_age requires valid Leela binpack filenames."
                    << endl;
                return;
            }

            out << "INFO (Leela_age): Prepared age-weighted file queue.\n";
            out << "  - original file entries   : " << original_file_count << endl;
            out << "  - weighted file entries   : " << params.filenames.size() << endl;
            out << "  - additional file entries : "
                << params.filenames.size() - original_file_count << endl;
            out << "  - queue expansion factor  : "
                << static_cast<double>(params.filenames.size())
                    / static_cast<double>(original_file_count) << endl;
        }

        out << "INFO: Input files:\n";
        for (auto s : params.filenames)
            out << "  - " << s << '\n';

        out << "INFO: Parameters:\n";
        if (!params.validation_set_file_name.empty())
        {
            out << "  - validation set           : " << params.validation_set_file_name << endl;
        }

        out << "  - epochs                   : " << epochs << endl;
        out << "  - epochs * minibatch size  : " << epochs * params.mini_batch_size << endl;
        out << "  - eval limit               : " << params.eval_limit << endl;
        out << "  - save only once           : " << (params.save_only_once ? "true" : "false") << endl;
        out << "  - shuffle on read          : " << (params.shuffle ? "true" : "false") << endl;

        if (params.leela_age > 0)
        {
            out << "  - Leela_age                : " << params.leela_age << endl;
        }

        out << "  - Loss Function            : " << LOSS_FUNCTION << endl;
        out << "  - minibatch size           : " << params.mini_batch_size << endl;

        out << "  - nn batch size            : " << params.nn_batch_size << endl;
        out << "  - nn batch size min        : " << params.nn_batch_size_min << endl;
        out << "  - nn batch size variable   : " << (params.nn_batch_size_variable ? "true" : "false") << endl;

        if (params.validation_set_file_name.empty())
        {
            out << "  - validation mode          : training-data sample" << endl;
            out << "  - nn validation size       : " << params.nn_mse_size << endl;
        }
        else
        {
            out << "  - validation mode          : entire validation file" << endl;
        }
        out << "  - nn options               : " << nn_options << endl;

        out << "  - learning rate            : " << params.learning_rate << endl;
        out << "  - learning rate min        : " << params.learning_rate_min << endl;
        if (params.lr_warmup_epochs > 0)
        {
            out << "  - lr warmup epochs         : " << params.lr_warmup_epochs << endl;
            out << "  - lr warmup start          : " << params.lr_warmup_start << endl;
        }
        out << "  - max grad                 : " << params.max_grad << endl;
        out << "  - use draws in training    : " << params.use_draw_games_in_training << endl;
        out << "  - use draws in validation  : " << params.use_draw_games_in_validation << endl;
        out << "  - skip repeated positions  : " << params.skip_duplicated_positions_in_training << endl;

        out << "  - winning prob coeff       : " << winning_probability_coefficient << endl;
        out << "  - use wdl                  : " << use_wdl << endl;

        out << "  - src score min value      : " << src_score_min_value << endl;
        out << "  - src score max value      : " << src_score_max_value << endl;
        out << "  - dest score min value     : " << dest_score_min_value << endl;
        out << "  - dest score max value     : " << dest_score_max_value << endl;

        out << "  - reduction gameply        : " << params.reduction_gameply << endl;

        out << "  - elmo lambda low          : " << elmo_lambda_low << endl;
        out << "  - elmo lambda high         : " << elmo_lambda_high << endl;
        out << "  - elmo lambda limit        : " << elmo_lambda_limit << endl;
        out << "  - eval save interval       : " << params.eval_save_interval << " sfens" << endl;
        out << "  - loss output interval     : " << params.loss_output_interval << " sfens" << endl;

        out << "  - sfen read size           : " << params.sfen_read_size << endl;
        out << "  - thread buffer size       : " << params.thread_buffer_size << endl;

        out << "  - seed                     : " << params.seed << endl;
        out << "  - verbose                  : " << (params.verbose ? "true" : "false") << endl;
        out << "  - assume quiet             : " << (params.assume_quiet ? "true" : "false") << endl;
        out << "  - use pure net eval        : " << (params.use_pure_net_eval ? "true" : "false") << endl;
        out << "  - smart fen skipping       : " << (params.smart_fen_skipping ? "true" : "false") << endl;

        out << "  - quiescence threshold     : " << params.quiescence_threshold << endl;
        out << "  - pvwalk search depth      : " << params.pvwalk_search_depth << endl;

        out << "  - shallow search depth     : " << params.shallow_search_depth << endl;

        if (params.auto_lr_drop) {
            out << "  - learning rate scheduling : every " << params.auto_lr_drop << " sfens" << endl;
        }
        else if (params.newbob_decay != 1.0) {
            out << "  - learning rate scheduling : "
                << (params.lr_warmup_epochs > 0
                    ? "linear warmup then newbob with decay"
                    : "newbob with decay")
                << endl;
            out << "  - newbob decay             : " << params.newbob_decay << endl;
            out << "  - decay step               : " << params.decay_step << endl;
            out << "  - newbob num trials        : " << params.newbob_num_trials << endl;
        }
        else {
            out << "  - learning rate scheduling : fixed learning rate" << endl;
        }

        out << endl;

        out << "INFO: Started initialization." << endl;

        Eval::NNUE::initialize_training(params.seed, out);
        Eval::NNUE::set_batch_size(params.nn_batch_size);
        Eval::NNUE::set_options(nn_options);

        LearnerThink learn_think(params);

        out << "Finished initialization." << endl;

        out.unlock();

        // Start learning.
        learn_think.learn(epochs);
    }

} // namespace Learner
