#include "long_tts.h"
#include <jni.h>
#include <cstring>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <new>
#include <string>

namespace {
using Engine = std::unique_ptr<long_tts, decltype(&long_tts_close)>;
using Samples = std::unique_ptr<int16_t, decltype(&long_tts_free)>;

struct Session {
    explicit Session(Engine e) : engine(std::move(e)) {}
    Engine engine;
    std::mutex mutex;
};

// IDs are never reused. A call retains the session even if the ID is removed.
std::mutex registry_mutex;
std::map<jlong, std::shared_ptr<Session>> registry;
jlong next_id = 1;

void raise(JNIEnv* env, const char* type, const char* message) {
    if (env->ExceptionCheck()) return;
    if (jclass cls = env->FindClass(type)) env->ThrowNew(cls, message);
}

void core_error(JNIEnv* env, jclass cls) {
    const char* msg = long_tts_error();
    if (!msg || !*msg) msg = "LongTts failed";
    const auto size = std::strlen(msg);
    if (size > static_cast<size_t>(std::numeric_limits<jsize>::max())) {
        raise(env, "java/lang/IllegalStateException", "LongTts failed");
        return;
    }
    auto method = env->GetStaticMethodID(cls, "throwNativeError", "([B)V");
    if (!method) return;
    auto bytes = env->NewByteArray(static_cast<jsize>(size));
    if (!bytes) return;
    env->SetByteArrayRegion(bytes, 0, static_cast<jsize>(size), reinterpret_cast<const jbyte*>(msg));
    if (!env->ExceptionCheck()) env->CallStaticVoidMethod(cls, method, bytes);
}

std::string read_utf8(JNIEnv* env, jbyteArray input) {
    jsize n = input ? env->GetArrayLength(input) : 0;
    std::string value(static_cast<size_t>(n), '\0');
    if (n) env->GetByteArrayRegion(input, 0, n, reinterpret_cast<jbyte*>(value.data()));
    if (value.empty() || value.find('\0') != std::string::npos) {
        raise(env, "java/lang/IllegalArgumentException", "Empty string or embedded NUL");
    }
    return value;
}

// C++ exceptions must never reach the VM. Preserve any pending Java exception.
template<class F>
auto checked(JNIEnv* env, F call) noexcept -> decltype(call()) {
    try {
        return call();
    } catch (const std::bad_alloc&) {
        raise(env, "java/lang/OutOfMemoryError", "Native allocation failed");
    } catch (...) {
        raise(env, "java/lang/IllegalStateException", "Unexpected native failure");
    }
    return decltype(call())();
}
}  // namespace

extern "C" JNIEXPORT jlong JNICALL
Java_io_github_anhao_longtts_LongTts_nativeOpen(JNIEnv* env, jclass cls, jbyteArray path, jint threads) {
    return checked(env, [&]() -> jlong {
        auto name = read_utf8(env, path);
        if (env->ExceptionCheck()) return 0;
        Engine engine(long_tts_open(name.c_str(), threads), long_tts_close);
        if (!engine) {
            core_error(env, cls);
            return 0;
        }
        auto session = std::make_shared<Session>(std::move(engine));
        std::lock_guard<std::mutex> lock(registry_mutex);
        if (next_id == std::numeric_limits<jlong>::max()) {
            raise(env, "java/lang/IllegalStateException", "No more session IDs");
            return 0;
        }
        registry.emplace(next_id, std::move(session));
        return next_id++;
    });
}

extern "C" JNIEXPORT jshortArray JNICALL
Java_io_github_anhao_longtts_LongTts_nativeSynthesize(JNIEnv* env, jclass cls, jlong id,
                                                      jbyteArray text, jint style) {
    return checked(env, [&]() -> jshortArray {
        std::shared_ptr<Session> session;
        {
            std::lock_guard<std::mutex> lock(registry_mutex);
            auto it = registry.find(id);
            if (it != registry.end()) session = it->second;
        }
        if (!session) {
            raise(env, "java/lang/IllegalStateException", "Invalid or closed LongTts handle");
            return nullptr;
        }
        auto sentence = read_utf8(env, text);
        if (env->ExceptionCheck()) return nullptr;
        std::lock_guard<std::mutex> lock(session->mutex);
        int16_t* ptr = nullptr;
        size_t count = 0;
        int status = long_tts_synthesize(session->engine.get(), sentence.c_str(), style, &ptr, &count);
        Samples pcm(ptr, long_tts_free);
        if (status != 0) {
            core_error(env, cls);
            return nullptr;
        }
        if (!pcm || !count || count > static_cast<size_t>(std::numeric_limits<jsize>::max())) {
            raise(env, "java/lang/IllegalStateException", "Invalid sample buffer");
            return nullptr;
        }
        auto n = static_cast<jsize>(count);
        jshortArray result = env->NewShortArray(n);
        if (result) env->SetShortArrayRegion(result, 0, n, pcm.get());
        return result;
    });
}

extern "C" JNIEXPORT void JNICALL
Java_io_github_anhao_longtts_LongTts_nativeClose(JNIEnv* env, jclass, jlong id) {
    checked(env, [&] {
        std::lock_guard<std::mutex> lock(registry_mutex);
        registry.erase(id);
    });
}
