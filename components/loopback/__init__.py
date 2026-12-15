"""A speaker that passes audio through and republishes it as a microphone.

Vendored from esphome/esphome#24359 (see speaker.py): between the mixer and
the I2S speaker, it hands voice_incubator what the satellite itself plays, so
"stop" said by its own reply doesn't end it.
"""
