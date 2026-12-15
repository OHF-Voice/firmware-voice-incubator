#pragma once

#ifdef USE_ESP32

#include "mixednet.h"
#include "mixednet_blob.h"

#include "esphome/components/microphone/microphone_source.h"
#include "esphome/components/ring_buffer/ring_buffer.h"
#include "esphome/core/helpers.h"
#include "esphome/core/static_task.h"

#include <freertos/FreeRTOS.h>
#include <freertos/queue.h>

#include <frontend.h>
#include <frontend_util.h>

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace esphome::voice_incubator {

/// Feature frames per spectrogram slice. Every microWakeWord model is trained
/// on this width, so a model that disagrees is rejected rather than run.
static constexpr uint8_t FEATURE_SIZE = 40;
/// Window length the frontend sees; only the step between windows is tunable.
static constexpr uint8_t FEATURE_DURATION_MS = 30;

/// Slices a model must see before it may report a detection, which is also how
/// long it is muted after one. Matches micro_wake_word.
static constexpr uint8_t MIN_SLICES_BEFORE_DETECTION = 100;

/// The VAD gate, the wake words a satellite listens for, and "stop".
static constexpr uint8_t MAX_MODEL_SLOTS = 6;

/// The model that is not a wake word: "stop", said alone. It runs only while
/// armed (``set_stop_armed``), so it stays loaded at no cost the rest of the time.
static constexpr const char *STOP_MODEL_ID = "stop";

/// What a model heard since the last report, for someone listening live.
struct ModelReport {
  std::string id;
  bool is_vad{false};
  uint8_t cutoff{0};
  uint8_t peak{0};
  uint8_t window{0};
};

/// A wake word detected, as the main loop takes it: the model, and the
/// probabilities (0-255) it came in with -- its sliding window's mean, which
/// met the cutoff, and the highest single inference in that window.
struct Detection {
  std::string wake_word;
  std::string model_id;
  uint8_t average{0};
  uint8_t max{0};
  uint8_t cutoff{0};
};

/// Detection settings that travel with a model instead of being compiled in.
struct ModelConfig {
  std::string id;
  std::string wake_word;
  bool is_vad{false};
  uint8_t probability_cutoff{217};  // 0.85 quantized to 0-255
  uint8_t sliding_window_size{5};
  uint8_t feature_step_size{10};
};

/// A model's streaming state on the audio stream: the executor's buffers, the
/// features waiting for a full input stride, and the sliding window of
/// probabilities.
struct ModelStream {
  MixedNetExecutor executor;

  /// Features accumulate here until the model has a full input stride.
  std::vector<int8_t> input;
  uint8_t stride_step{0};

  std::vector<uint8_t> recent;
  uint8_t last_n_index{0};
  int16_t ignore_windows{-static_cast<int16_t>(MIN_SLICES_BEFORE_DETECTION)};
  bool fresh{false};

  bool setup(const MixedNetBlob &parsed, uint8_t sliding_window_size);
  void feed(const int8_t *features, uint8_t input_frames, uint8_t cutoff, uint8_t window);
  bool detected(uint8_t cutoff, uint8_t window);
  /// The window's mean is over the cutoff, with no wait after a reset: for the
  /// playback, whose matches never answer anything.
  bool above(uint8_t cutoff) const;
  void reset_probabilities();
  /// Starts the stream over, as after a gap in its audio.
  void restart();
  /// The window's mean and highest probability, as a detection reports them.
  void summarize(uint8_t *average, uint8_t *max) const;
};

/// One loaded wake word (or VAD) model and its streaming detection state.
struct WakeModel {
  ModelConfig config;
  /// The received blob. Op weights point into it, so it outlives the executors.
  RAMUniquePtr<uint8_t[]> blob;
  /// Where the blob starts inside `blob`: 16-byte aligned, so the packer's
  /// aligned weights stay aligned for esp-nn.
  uint8_t *blob_data{nullptr};
  size_t blob_size{0};
  MixedNetBlob parsed;
  /// On the wake microphone.
  ModelStream stream;
  /// "Stop" only, with playback rejection: the same model on what the
  /// satellite itself plays (WakeDetector::set_playback_rejection).
  std::unique_ptr<ModelStream> playback;
  /// Fed and asked; off for "stop" while it is not armed.
  bool enabled{true};

  uint8_t peak_since_log{0};
  /// Highest since the last report (``take_report``): each inference's
  /// probability, and the window's mean, which is what meets the cutoff.
  uint8_t report_peak{0};
  uint8_t report_window{0};

  void feed(const int8_t *features) {
    this->stream.feed(features, this->parsed.input_frames(), this->config.probability_cutoff,
                      this->config.sliding_window_size);
  }
  bool detected() { return this->stream.detected(this->config.probability_cutoff, this->config.sliding_window_size); }
  void reset_probabilities() { this->stream.reset_probabilities(); }
};

/// Runs streaming wake word models over the microphone without TFLite.
///
/// Models are not compiled in: the app pushes them over the voice_incubator socket,
/// so the wake word can change without reflashing. Inference runs on its own
/// task, since doing it on the microphone's task would stall the capture that
/// also feeds the call's pre-roll buffer.
class WakeDetector {
 public:
  void set_microphone_source(microphone::MicrophoneSource *source) { this->mic_source_ = source; }
  microphone::MicrophoneSource *microphone_source() const { return this->mic_source_; }
  void set_feature_step_size(uint8_t step_ms) { this->feature_step_size_ = step_ms; }
  void set_task_stack_in_psram(bool in_psram) { this->task_stack_in_psram_ = in_psram; }
  /// What the satellite itself plays, as a 16 kHz microphone (a loopback
  /// speaker's, resampled). While "stop" is armed, a second instance of it runs
  /// there, and "stop" heard by the microphone is ignored when the playback
  /// said it in the ``window_ms`` before: the echo canceller doesn't remove all
  /// of a reply's own "stop".
  void set_playback_rejection(microphone::MicrophoneSource *source, uint32_t window_ms) {
    this->playback_source_ = source;
    this->playback_window_us_ = static_cast<int64_t>(window_ms) * 1000;
  }

  bool setup();

  /// Starts the microphone and the inference task. No-op without a loaded model.
  bool start();
  void stop();
  bool is_running() const { return this->running_; }
  bool has_models() const { return this->loaded_count_ > 0; }

  /// Staged model transfer, driven by the socket from the main loop.
  bool begin_model(const ModelConfig &config, size_t size);
  bool append_model(const uint8_t *data, size_t len);
  /// Parses the staged blob and installs it, replacing whatever held that slot.
  bool finish_model(std::string *error);
  void abort_model();
  void clear_models();

  /// Run "stop" or not, now and when it is pushed later. Armed afresh, it
  /// waits out MIN_SLICES_BEFORE_DETECTION before it may fire.
  void set_stop_armed(bool armed);

  /// Pops one detection, or returns false. Called from the main loop.
  bool take_detection(Detection *out);
  /// Every model's highest probabilities since the last call, which resets them.
  void take_report(std::vector<ModelReport> *out);

  size_t model_count() const { return this->loaded_count_; }
  size_t total_arena_size() const;

 protected:
  static void inference_task(void *params);
  void run_();
  /// One stream's audio, staged between reads, through its own frontend.
  struct StreamInput {
    std::unique_ptr<ring_buffer::RingBuffer> ring;
    struct FrontendState frontend {};
    std::vector<uint8_t> staging;
    size_t held{0};
  };
  /// Reads what the stream has (waiting up to ``wait``) and turns it into
  /// features, each handed to the models.
  void read_stream_(StreamInput &input, TickType_t wait);
  bool generate_features_(struct FrontendState *frontend, const int16_t *audio, size_t samples_available,
                          int8_t *features, size_t *samples_read);
  /// ``time_us``: when the newest sample behind the features was captured.
  void process_features_(const int8_t *features, int64_t time_us);
  void queue_detection_(uint8_t index, const ModelStream &stream);

  // Playback rejection (set_playback_rejection).
  static constexpr size_t PLAYBACK_BLOCK_SAMPLES = 160;  // 10 ms
  struct PlaybackBlock {
    int16_t samples[PLAYBACK_BLOCK_SAMPLES];
    int64_t end_us;  // when its last sample left the speaker
    uint32_t sequence;
  };
  /// Main loop: runs the playback's "stop" only while the microphone's does.
  void update_playback_();
  /// On the playback microphone's task: 10 ms blocks, timed, for the inference task.
  void receive_playback_(const microphone::AudioCapture &capture);
  /// Inference task, models_lock_ held: the playback's "stop" over what has
  /// arrived, up to ``mic_us``. It never waits for more.
  void process_playback_(WakeModel &stop, int64_t mic_us);

  microphone::MicrophoneSource *playback_source_{nullptr};
  int64_t playback_window_us_{0};
  QueueHandle_t playback_queue_{nullptr};
  struct FrontendState playback_frontend_ {};
  bool playback_frontend_ready_{false};
  // Written only by receive_playback_.
  PlaybackBlock playback_block_{};
  size_t playback_fill_{0};
  int64_t playback_next_us_{0};
  uint16_t playback_silent_blocks_{0};
  // Main loop, under models_lock_.
  bool playback_active_{false};
  // Inference task, under models_lock_.
  PlaybackBlock playback_work_{};
  uint32_t playback_next_sequence_{0};
  /// The latest stretch where the playback's "stop" was over its cutoff.
  bool playback_above_{false};
  bool playback_matched_{false};
  int64_t playback_match_start_us_{0};
  int64_t playback_match_end_us_{0};
  /// The microphone's "stop" was the playback's: ignored until it falls below its cutoff.
  bool ignoring_stop_{false};
  // For the report when the playback stops running.
  uint32_t playback_blocks_{0};
  int64_t playback_busy_us_{0};
  uint16_t playback_matches_{0};
  uint16_t playback_rejections_{0};
  /// The wake microphone's timeline (with playback rejection only): when the
  /// newest sample written to main_.ring was captured.
  Mutex capture_lock_;
  int64_t mic_end_us_{0};

  /// What the inference task queues for the main loop: the model by slot, and
  /// its probabilities then (``Detection``).
  struct QueuedDetection {
    uint8_t index{0};
    uint8_t average{0};
    uint8_t max{0};
  };

  microphone::MicrophoneSource *mic_source_{nullptr};
  StreamInput main_;

  struct FrontendConfig frontend_config_ {};
  bool frontend_ready_{false};

  /// Guards models_ between the inference task and the main loop.
  Mutex models_lock_;
  std::vector<std::unique_ptr<WakeModel>> models_;
  size_t loaded_count_{0};
  bool stop_armed_{false};

  // Staging for an in-flight transfer; only touched from the main loop.
  ModelConfig staging_config_;
  RAMUniquePtr<uint8_t[]> staging_blob_;
  uint8_t *staging_data_{nullptr};  // 16-byte aligned, inside staging_blob_
  size_t staging_size_{0};
  size_t staging_filled_{0};

  QueueHandle_t detection_queue_{nullptr};
  StaticTask task_;
  uint8_t feature_step_size_{10};
  bool task_stack_in_psram_{false};
  uint32_t slices_seen_{0};
  int32_t audio_peak_{0};
  volatile bool running_{false};
  volatile bool stop_requested_{false};
};

}  // namespace esphome::voice_incubator

#endif  // USE_ESP32
