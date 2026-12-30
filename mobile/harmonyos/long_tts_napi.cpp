#include "long_tts.h"
#include <napi/native_api.h>

#include <cmath>
#include <limits.h>
#include <memory>
#include <mutex>
#include <string>

namespace {
struct Job {
    napi_async_work work = nullptr;
    napi_deferred deferred = nullptr;
    bool release = false;
    std::string path, text, error;
    int style = 0, threads = 0;
    int16_t *pcm = nullptr;
    size_t samples = 0;

    ~Job() {
        if (pcm) long_tts_free(pcm);
    }
};

struct Cache {
    std::mutex mutex;
    std::unique_ptr<long_tts, decltype(&long_tts_close)> model{nullptr, long_tts_close};
    std::string path;
    int threads = 0;
};

// Only the worker ever waits for the model. No N-API calls from this thread.
void Execute(napi_env, void *data) {
    auto &job = *static_cast<Job *>(data);
    static Cache cache;
    std::lock_guard<std::mutex> lock(cache.mutex);
    if (job.release) {
        cache.model.reset();
        cache.path.clear();
        return;
    }
    if (!cache.model || cache.path != job.path || cache.threads != job.threads) {
        cache.model.reset();  // Close before allocating a different model.
        cache.model.reset(long_tts_open(job.path.c_str(), job.threads));
        if (!cache.model) {
            job.error = long_tts_error();
            return;
        }
        cache.path = job.path;
        cache.threads = job.threads;
    }
    if (long_tts_synthesize(cache.model.get(), job.text.c_str(), job.style,
                            &job.pcm, &job.samples) != 0) {
        job.error = long_tts_error();
    }
}

void Reject(napi_env env, napi_deferred deferred, const char *message) {
    napi_value text, error;
    napi_create_string_utf8(env, message, NAPI_AUTO_LENGTH, &text);
    napi_create_error(env, nullptr, text, &error);
    napi_reject_deferred(env, deferred, error);
}

void FreePcm(napi_env, void *pcm, void *) {
    long_tts_free(static_cast<int16_t *>(pcm));
}

void Complete(napi_env env, napi_status status, void *data) {
    std::unique_ptr<Job> job(static_cast<Job *>(data));
    napi_delete_async_work(env, job->work);
    napi_value result;
    if (status != napi_ok) {
        Reject(env, job->deferred, "long-tts work cancelled");
    } else if (!job->error.empty()) {
        Reject(env, job->deferred, job->error.c_str());
    } else if (job->release) {
        napi_get_undefined(env, &result);
        napi_resolve_deferred(env, job->deferred, result);
    } else if (!job->pcm || !job->samples || job->samples > SIZE_MAX / sizeof(int16_t) ||
               napi_create_external_arraybuffer(env, job->pcm, job->samples * sizeof(int16_t),
                                                FreePcm, nullptr, &result) != napi_ok) {
        Reject(env, job->deferred, "Could not create long-tts PCM buffer");
    } else {
        job->pcm = nullptr;  // The ArrayBuffer now owns the samples, independent of the model.
        napi_resolve_deferred(env, job->deferred, result);
    }
}

bool ReadString(napi_env env, napi_value value, size_t limit, std::string &out) {
    size_t size = 0, copied = 0;
    if (napi_get_value_string_utf8(env, value, nullptr, 0, &size) != napi_ok ||
        !size || size > limit) return false;
    out.resize(size + 1);
    if (napi_get_value_string_utf8(env, value, out.data(), out.size(), &copied) != napi_ok ||
        copied != size) return false;
    out.resize(size);
    return out.find('\0') == std::string::npos;
}

bool ReadInt(napi_env env, napi_value value, int min, int max, int &out) {
    double number;
    if (napi_get_value_double(env, value, &number) != napi_ok ||
        !(number >= min && number <= max) || number != std::trunc(number)) return false;
    out = static_cast<int>(number);
    return true;
}

napi_value Submit(napi_env env, napi_callback_info info, bool release) {
    auto job = std::make_unique<Job>();
    job->release = release;
    napi_value promise;
    if (napi_create_promise(env, &job->deferred, &promise) != napi_ok) {
        napi_throw_error(env, nullptr, "Could not create long-tts promise");
        return nullptr;
    }
    napi_value args[5];
    size_t argc = 5;
    if (napi_get_cb_info(env, info, &argc, args, nullptr, nullptr) != napi_ok ||
        argc != (release ? 0u : 4u)) {
        Reject(env, job->deferred, release ? "Expected release()" :
               "Expected synthesize(path, text, style, threads)");
        return promise;
    }
    if (!release && (!ReadString(env, args[0], PATH_MAX - 1, job->path) ||
                     !ReadString(env, args[1], 512, job->text) ||
                     !ReadInt(env, args[2], 0, 7, job->style) ||
                     !ReadInt(env, args[3], 1, 4, job->threads))) {
        Reject(env, job->deferred, "Expected a path, text (1-512 UTF-8 bytes), "
               "integer style (0-7) and integer threads (1-4)");
        return promise;
    }

    napi_value name;
    if (napi_create_string_utf8(env, release ? "longtts.release" : "longtts.synthesize",
                                NAPI_AUTO_LENGTH, &name) != napi_ok ||
        napi_create_async_work(env, nullptr, name, Execute, Complete, job.get(), &job->work) != napi_ok ||
        napi_queue_async_work(env, job->work) != napi_ok) {
        if (job->work) napi_delete_async_work(env, job->work);
        Reject(env, job->deferred, "Could not queue long-tts work");
    } else {
        job.release();  // Complete takes ownership.
    }
    return promise;
}

napi_value Synthesize(napi_env env, napi_callback_info info) {
    return Submit(env, info, false);
}

napi_value Release(napi_env env, napi_callback_info info) {
    return Submit(env, info, true);
}

napi_value Init(napi_env env, napi_value exports) {
    const napi_property_descriptor properties[] = {
        {"synthesize", nullptr, Synthesize, nullptr, nullptr, nullptr, napi_default, nullptr},
        {"release", nullptr, Release, nullptr, nullptr, nullptr, napi_default, nullptr},
    };
    if (napi_define_properties(env, exports, 2, properties) != napi_ok) {
        napi_throw_error(env, nullptr, "Could not register long-tts");
        return nullptr;
    }
    return exports;
}
}  // namespace

NAPI_MODULE(longtts, Init)
