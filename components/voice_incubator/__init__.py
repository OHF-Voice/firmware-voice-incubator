"""The Voice Incubator satellite component.

Streams microphone audio to the Voice Incubator app over a plain TCP
connection, and plays back the audio it sends in return (PROTOCOL.md).

Wake word detection runs here too, on mixednet-executor rather than TFLite. No
model is compiled in: the app pushes one over the same socket after connecting,
so the wake word can be changed without reflashing.
"""

from esphome import automation
import esphome.codegen as cg
from esphome.components import esp32, microphone, psram, socket, speaker
import esphome.config_validation as cv
from esphome.const import (
    CONF_ID,
    CONF_MICROPHONE,
    CONF_PORT,
    CONF_SPEAKER,
    CONF_TRIGGER_ID,
)

CODEOWNERS = ["@synesthesiam"]
DEPENDENCIES = ["esp32", "microphone", "network", "speaker"]
AUTO_LOAD = ["json", "ring_buffer"]

CONF_CALL_TIMEOUT = "call_timeout"
CONF_FEATURE_STEP_SIZE = "feature_step_size"
CONF_ON_CALL_END = "on_call_end"
CONF_ON_CALL_START = "on_call_start"
CONF_ON_CONNECTED = "on_connected"
CONF_ON_DISCONNECTED = "on_disconnected"
CONF_ON_EVENT = "on_event"
CONF_ON_LISTEN = "on_listen"
CONF_ON_MODEL_LOADED = "on_model_loaded"
CONF_ON_STOP_WORD = "on_stop_word"
CONF_OUTPUT_BUFFER = "output_buffer"
CONF_OUTPUT_SAMPLE_RATE = "output_sample_rate"
CONF_PREROLL = "preroll"
CONF_STATUS_INTERVAL = "status_interval"
CONF_TASK_STACK_IN_PSRAM = "task_stack_in_psram"
CONF_VOLUME = "volume"
CONF_AEC_MICROPHONE = "aec_microphone"
CONF_MODEL = "model"
CONF_AEC_LEAD = "aec_lead"
CONF_WAKE_MICROPHONE = "wake_microphone"
CONF_PLAYBACK_REJECTION = "playback_rejection"
CONF_WINDOW = "window"

# The only format the prototype speaks on the wire.
SAMPLE_RATE = 16000

voice_incubator_ns = cg.esphome_ns.namespace("voice_incubator")
VoiceIncubator = voice_incubator_ns.class_("VoiceIncubator", cg.Component)
CallEventData = voice_incubator_ns.struct("CallEventData")

StartCallAction = voice_incubator_ns.class_("StartCallAction", automation.Action)
EndCallAction = voice_incubator_ns.class_("EndCallAction", automation.Action)
CancelCallAction = voice_incubator_ns.class_("CancelCallAction", automation.Action)
SendEventAction = voice_incubator_ns.class_("SendEventAction", automation.Action)
StopWordAction = voice_incubator_ns.class_("StopWordAction", automation.Action)
EndIntercomAction = voice_incubator_ns.class_("EndIntercomAction", automation.Action)
IsInCallCondition = voice_incubator_ns.class_("IsInCallCondition", automation.Condition)
IsConnectedCondition = voice_incubator_ns.class_("IsConnectedCondition", automation.Condition)
IsIntercomCondition = voice_incubator_ns.class_("IsIntercomCondition", automation.Condition)

CallStartTrigger = voice_incubator_ns.class_("CallStartTrigger", automation.Trigger.template())


CONFIG_SCHEMA = cv.Schema(
    {
        cv.GenerateID(): cv.declare_id(VoiceIncubator),
        # What the device is, told to the app (PROTOCOL.md: HELLO "model"):
        # voice-pe, box-3, ...
        cv.Optional(CONF_MODEL): cv.All(cv.string_strict, cv.Length(min=1, max=32)),
        # Buffered and streamed to the app. Passive: the wake word source below
        # is what actually keeps the microphone running.
        cv.Required(CONF_MICROPHONE): microphone.microphone_source_schema(
            min_bits_per_sample=16,
            max_bits_per_sample=16,
            min_channels=1,
            max_channels=1,
        ),
        # Fed to the wake word models. On a VPE this is the noise-suppressed
        # channel, which is quieter than the AGC channel streamed to the app.
        cv.Required(CONF_WAKE_MICROPHONE): microphone.microphone_source_schema(
            min_bits_per_sample=16,
            max_bits_per_sample=16,
            min_channels=1,
            max_channels=1,
        ),
        # Optional second capture of the same call, tapped earlier in the XMOS
        # pipeline. Recorded alongside the first; the command is still split
        # from the first.
        cv.Optional(CONF_AEC_MICROPHONE): microphone.microphone_source_schema(
            min_bits_per_sample=16,
            max_bits_per_sample=16,
            min_channels=1,
            max_channels=1,
        ),
        # How far the second capture runs ahead of the first, told to the app:
        # the XMOS's AEC tap leads its AGC tap by 56.5 ms (the app's default);
        # two channels delayed alike say 0ms.
        cv.Optional(CONF_AEC_LEAD): cv.positive_time_period_microseconds,
        # Must match what the pushed models were trained with; the device
        # rejects a model whose manifest disagrees.
        cv.Optional(CONF_FEATURE_STEP_SIZE, default=10): cv.int_range(min=5, max=30),
        cv.Optional(CONF_TASK_STACK_IN_PSRAM, default=False): cv.boolean,
        # What the satellite itself plays, as a microphone (a loopback
        # speaker's, resampled to 16 kHz): while "stop" is armed, it runs there
        # too, and "stop" heard by the microphone is ignored when the playback
        # said it in the `window` before. The echo canceller doesn't remove all
        # of a reply's own "stop" (esphome/esphome#24359).
        cv.Optional(CONF_PLAYBACK_REJECTION): cv.Schema(
            {
                cv.Required(CONF_MICROPHONE): microphone.microphone_source_schema(
                    min_bits_per_sample=16,
                    max_bits_per_sample=16,
                    min_channels=1,
                    max_channels=1,
                ),
                cv.Optional(CONF_WINDOW, default="250ms"): cv.All(
                    cv.positive_time_period_milliseconds,
                    cv.Range(max=cv.TimePeriod(milliseconds=1000)),
                ),
            }
        ),
        cv.Required(CONF_SPEAKER): cv.use_id(speaker.Speaker),
        cv.Optional(CONF_PORT, default=6055): cv.port,
        # Audio kept before the wake word fires, replayed at the head of the call.
        cv.Optional(CONF_PREROLL, default="1.5s"): cv.positive_time_period_milliseconds,
        # Playback jitter buffer; also the number reported back as free space.
        cv.Optional(
            CONF_OUTPUT_BUFFER, default="1s"
        ): cv.positive_time_period_milliseconds,
        # The highest rate the app may send playback in: the speaker's, so it
        # plays unresampled. 16000 (the microphone's) is always accepted.
        cv.Optional(CONF_OUTPUT_SAMPLE_RATE, default=16000): cv.one_of(16000, 48000, int=True),
        cv.Optional(
            CONF_CALL_TIMEOUT, default="30s"
        ): cv.positive_time_period_milliseconds,
        cv.Optional(
            CONF_STATUS_INTERVAL, default="200ms"
        ): cv.positive_time_period_milliseconds,
        # The VPE's amplifier audibly distorts near full scale.
        cv.Optional(CONF_VOLUME, default=0.7): cv.percentage,
        cv.Optional(CONF_ON_CALL_START): automation.validate_automation(single=True),
        cv.Optional(CONF_ON_CALL_END): automation.validate_automation(single=True),
        cv.Optional(CONF_ON_EVENT): automation.validate_automation(single=True),
        cv.Optional(CONF_ON_CONNECTED): automation.validate_automation(single=True),
        cv.Optional(CONF_ON_DISCONNECTED): automation.validate_automation(single=True),
        cv.Optional(CONF_ON_MODEL_LOADED): automation.validate_automation(single=True),
        # "Stop" heard in a call, while armed (voice_incubator.enable_stop_word).
        cv.Optional(CONF_ON_STOP_WORD): automation.validate_automation(single=True),
        # The app hung up wanting an answer: start the call that hears it
        # (voice_incubator.start with wake_word follow_up and no pre-roll).
        cv.Optional(CONF_ON_LISTEN): automation.validate_automation(single=True),
    }
).extend(cv.COMPONENT_SCHEMA)


def _consume_sockets(config):
    socket.consume_sockets(1, "voice_incubator", socket.SocketType.TCP_LISTEN)(config)
    socket.consume_sockets(1, "voice_incubator")(config)
    return config


FINAL_VALIDATE_SCHEMA = cv.All(
    cv.Schema(
        {
            cv.Required(CONF_MICROPHONE): microphone.final_validate_microphone_source_schema(
                "voice_incubator", sample_rate=SAMPLE_RATE
            ),
            cv.Required(CONF_WAKE_MICROPHONE): microphone.final_validate_microphone_source_schema(
                "voice_incubator", sample_rate=SAMPLE_RATE
            ),
            cv.Optional(CONF_AEC_MICROPHONE): microphone.final_validate_microphone_source_schema(
                "voice_incubator", sample_rate=SAMPLE_RATE
            ),
            cv.Optional(CONF_PLAYBACK_REJECTION): cv.Schema(
                {
                    cv.Required(
                        CONF_MICROPHONE
                    ): microphone.final_validate_microphone_source_schema(
                        "voice_incubator playback", sample_rate=SAMPLE_RATE
                    ),
                },
                extra=cv.ALLOW_EXTRA,
            ),
        },
        extra=cv.ALLOW_EXTRA,
    ),
    _consume_sockets,
)


async def to_code(config):
    var = cg.new_Pvariable(config[CONF_ID])
    await cg.register_component(var, config)

    # Passive: the wake word source is the one that starts and stops the
    # microphone, so the pre-roll buffer fills without a second start/stop ref.
    mic_source = await microphone.microphone_source_to_code(
        config[CONF_MICROPHONE], passive=True
    )
    cg.add(var.set_microphone_source(mic_source))

    wake_source = await microphone.microphone_source_to_code(
        config[CONF_WAKE_MICROPHONE], passive=False
    )
    cg.add(var.set_wake_microphone_source(wake_source))

    if CONF_AEC_MICROPHONE in config:
        aec_source = await microphone.microphone_source_to_code(
            config[CONF_AEC_MICROPHONE], passive=True
        )
        cg.add(var.set_aec_microphone_source(aec_source))
    if CONF_AEC_LEAD in config:
        cg.add(var.set_aec_lead_samples(round(config[CONF_AEC_LEAD].total_microseconds * SAMPLE_RATE / 1_000_000)))
    cg.add(var.set_feature_step_size(config[CONF_FEATURE_STEP_SIZE]))
    if rejection := config.get(CONF_PLAYBACK_REJECTION):
        # Started only while "stop" runs.
        playback_source = await microphone.microphone_source_to_code(
            rejection[CONF_MICROPHONE], passive=False
        )
        cg.add(
            var.set_playback_rejection(
                playback_source,
                rejection[CONF_WINDOW].total_milliseconds,
            )
        )

    if config[CONF_TASK_STACK_IN_PSRAM]:
        cg.add(var.set_wake_task_stack_in_psram(True))
        psram.request_external_task_stack()

    # The spectrogram frontend the models were trained against. mixednet-executor
    # needs nothing else at runtime, so no TFLite interpreter is pulled in.
    esp32.add_idf_component(name="esphome/esp-micro-speech-features", ref="1.2.3")
    # esp-nn's kernels for the dense and depthwise ops (ESP32-S3 assembly), the
    # version micro_wake_word pins so the two never ask for different ones.
    esp32.add_idf_component(name="espressif/esp-nn", ref="1.1.2")
    cg.add_build_flag("-DMIXEDNET_USE_ESP_NN")

    spk = await cg.get_variable(config[CONF_SPEAKER])
    cg.add(var.set_speaker(spk))

    cg.add(var.set_port(config[CONF_PORT]))
    cg.add(var.set_preroll_ms(config[CONF_PREROLL].total_milliseconds))
    cg.add(var.set_output_buffer_ms(config[CONF_OUTPUT_BUFFER].total_milliseconds))
    cg.add(var.set_max_output_rate(config[CONF_OUTPUT_SAMPLE_RATE]))
    cg.add(var.set_call_timeout_ms(config[CONF_CALL_TIMEOUT].total_milliseconds))
    cg.add(var.set_status_interval_ms(config[CONF_STATUS_INTERVAL].total_milliseconds))
    cg.add(var.set_volume(config[CONF_VOLUME]))
    if CONF_MODEL in config:
        cg.add(var.set_model(config[CONF_MODEL]))

    if CONF_ON_CALL_START in config:
        await automation.build_automation(
            var.get_call_start_trigger(),
            [(cg.std_string, "wake_word")],
            config[CONF_ON_CALL_START],
        )

    if CONF_ON_CALL_END in config:
        await automation.build_automation(
            var.get_call_end_trigger(),
            [(cg.std_string, "reason")],
            config[CONF_ON_CALL_END],
        )

    if CONF_ON_EVENT in config:
        await automation.build_automation(
            var.get_event_trigger(),
            [(cg.std_string, "event_type"), (CallEventData, "event_data")],
            config[CONF_ON_EVENT],
        )

    if CONF_ON_CONNECTED in config:
        await automation.build_automation(
            var.get_connected_trigger(), [], config[CONF_ON_CONNECTED]
        )

    if CONF_ON_DISCONNECTED in config:
        await automation.build_automation(
            var.get_disconnected_trigger(), [], config[CONF_ON_DISCONNECTED]
        )

    if CONF_ON_MODEL_LOADED in config:
        await automation.build_automation(
            var.get_model_loaded_trigger(),
            [(cg.std_string, "model_id")],
            config[CONF_ON_MODEL_LOADED],
        )

    if CONF_ON_STOP_WORD in config:
        await automation.build_automation(
            var.get_stop_word_trigger(), [], config[CONF_ON_STOP_WORD]
        )

    if CONF_ON_LISTEN in config:
        await automation.build_automation(
            var.get_listen_trigger(), [], config[CONF_ON_LISTEN]
        )


VOICE_INCUBATOR_ACTION_SCHEMA = cv.Schema({cv.GenerateID(): cv.use_id(VoiceIncubator)})


@automation.register_action(
    "voice_incubator.start",
    StartCallAction,
    cv.maybe_simple_value(
        {
            cv.GenerateID(): cv.use_id(VoiceIncubator),
            cv.Optional("wake_word", default=""): cv.templatable(cv.string),
            # What was heard before it to send (default: the configured
            # pre-roll); an answer the app asked for wants none.
            cv.Optional(CONF_PREROLL): cv.templatable(
                cv.positive_time_period_milliseconds
            ),
        },
        key="wake_word",
    ),
    synchronous=True,
)
async def start_call_action_to_code(config, action_id, template_arg, args):
    var = cg.new_Pvariable(action_id, template_arg)
    await cg.register_parented(var, config[CONF_ID])
    templ = await cg.templatable(config["wake_word"], args, cg.std_string)
    cg.add(var.set_wake_word(templ))
    if CONF_PREROLL in config:
        templ = await cg.templatable(config[CONF_PREROLL], args, cg.uint32)
        cg.add(var.set_preroll(templ))
    return var


@automation.register_action(
    "voice_incubator.send_event",
    SendEventAction,
    cv.maybe_simple_value(
        {
            cv.GenerateID(): cv.use_id(VoiceIncubator),
            cv.Required("type"): cv.templatable(cv.string),
        },
        key="type",
    ),
    synchronous=True,
)
async def send_event_action_to_code(config, action_id, template_arg, args):
    var = cg.new_Pvariable(action_id, template_arg)
    await cg.register_parented(var, config[CONF_ID])
    templ = await cg.templatable(config["type"], args, cg.std_string)
    cg.add(var.set_type(templ))
    return var


@automation.register_action(
    "voice_incubator.end",
    EndCallAction,
    cv.maybe_simple_value(
        {
            cv.GenerateID(): cv.use_id(VoiceIncubator),
            cv.Optional("reason", default="device"): cv.templatable(cv.string),
        },
        key="reason",
    ),
    synchronous=True,
)
async def end_call_action_to_code(config, action_id, template_arg, args):
    var = cg.new_Pvariable(action_id, template_arg)
    await cg.register_parented(var, config[CONF_ID])
    templ = await cg.templatable(config["reason"], args, cg.std_string)
    cg.add(var.set_reason(templ))
    return var


@automation.register_action(
    "voice_incubator.cancel", CancelCallAction, VOICE_INCUBATOR_ACTION_SCHEMA, synchronous=True
)
async def cancel_call_action_to_code(config, action_id, template_arg, args):
    var = cg.new_Pvariable(action_id, template_arg)
    await cg.register_parented(var, config[CONF_ID])
    return var


@automation.register_action(
    "voice_incubator.enable_stop_word", StopWordAction, VOICE_INCUBATOR_ACTION_SCHEMA, synchronous=True
)
async def enable_stop_word_action_to_code(config, action_id, template_arg, args):
    var = cg.new_Pvariable(action_id, template_arg, True)
    await cg.register_parented(var, config[CONF_ID])
    return var


@automation.register_action(
    "voice_incubator.disable_stop_word", StopWordAction, VOICE_INCUBATOR_ACTION_SCHEMA, synchronous=True
)
async def disable_stop_word_action_to_code(config, action_id, template_arg, args):
    var = cg.new_Pvariable(action_id, template_arg, False)
    await cg.register_parented(var, config[CONF_ID])
    return var


@automation.register_condition(
    "voice_incubator.is_in_call", IsInCallCondition, VOICE_INCUBATOR_ACTION_SCHEMA
)
async def is_in_call_to_code(config, condition_id, template_arg, args):
    var = cg.new_Pvariable(condition_id, template_arg)
    await cg.register_parented(var, config[CONF_ID])
    return var


@automation.register_condition(
    "voice_incubator.is_connected", IsConnectedCondition, VOICE_INCUBATOR_ACTION_SCHEMA
)
async def is_connected_to_code(config, condition_id, template_arg, args):
    var = cg.new_Pvariable(condition_id, template_arg)
    await cg.register_parented(var, config[CONF_ID])
    return var


@automation.register_action(
    "voice_incubator.end_intercom", EndIntercomAction, VOICE_INCUBATOR_ACTION_SCHEMA, synchronous=True
)
async def end_intercom_action_to_code(config, action_id, template_arg, args):
    var = cg.new_Pvariable(action_id, template_arg)
    await cg.register_parented(var, config[CONF_ID])
    return var


@automation.register_condition(
    "voice_incubator.is_intercom", IsIntercomCondition, VOICE_INCUBATOR_ACTION_SCHEMA
)
async def is_intercom_to_code(config, condition_id, template_arg, args):
    var = cg.new_Pvariable(condition_id, template_arg)
    await cg.register_parented(var, config[CONF_ID])
    return var
