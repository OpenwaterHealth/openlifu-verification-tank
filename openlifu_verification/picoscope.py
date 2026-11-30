"""
Picoscope wrapper class for simplified data acquisition.

This module provides a clean, Pythonic interface to the PicoScope 5000A series
oscilloscopes using the picosdk library. It wraps the low-level C API calls
into an easy-to-use context manager.

Example usage:
    with Picoscope() as scope:
        scope.set_channel('A', range_mv=100, coupling='DC')
        scope.set_channel('B', range_mv=5000, coupling='DC')
        scope.set_trigger(channel='B', threshold_mv=500, direction='rising')
        data = scope.capture_data(pre_trigger=2500, post_trigger=10000, timebase=8)
        print(f"Channel A: {data['A']}")
        print(f"Channel B: {data['B']}")
        print(f"Time: {data['time']}")
"""

import ctypes
import logging
import time
from typing import Dict, Optional, Tuple, Union, Literal
import numpy as np

from picosdk.functions import adc2mV, assert_pico_ok, mV2adc
from picosdk.ps5000a import ps5000a as ps
try:
    from picosdk.constants import PICO_INFO
except ImportError:  # older picosdk fallback
    PICO_INFO = {}

logger = logging.getLogger(__name__)


class PicoscopeError(Exception):
    """Custom exception for Picoscope-related errors."""
    pass

# Define available ranges in mV for easy reference
RANGES_MV = {
    10: ps.PS5000A_RANGE["PS5000A_10MV"],
    20: ps.PS5000A_RANGE["PS5000A_20MV"],
    50: ps.PS5000A_RANGE["PS5000A_50MV"],
    100: ps.PS5000A_RANGE["PS5000A_100MV"],
    200: ps.PS5000A_RANGE["PS5000A_200MV"],
    500: ps.PS5000A_RANGE["PS5000A_500MV"],
    1000: ps.PS5000A_RANGE["PS5000A_1V"],
    2000: ps.PS5000A_RANGE["PS5000A_2V"],
    5000: ps.PS5000A_RANGE["PS5000A_5V"],
    10000: ps.PS5000A_RANGE["PS5000A_10V"],
    20000: ps.PS5000A_RANGE["PS5000A_20V"],
    50000: ps.PS5000A_RANGE["PS5000A_50V"],
}

# Reverse lookup: PS5000A range enum -> full-scale mV. Used by rapid-block
# retrieval, which converts ADC counts to mV via numpy for speed rather
# than looping through ``adc2mV`` for every segment.
_RANGE_ENUM_TO_MV = {v: k for k, v in RANGES_MV.items()}


def _range_enum_to_mv(range_enum) -> int:
    """Return the full-scale value in mV for a PS5000A range enum."""
    try:
        return _RANGE_ENUM_TO_MV[range_enum]
    except KeyError:
        raise ValueError(f"Unknown PS5000A range enum: {range_enum!r}")

CHANNELS = {
    'A': ps.PS5000A_CHANNEL["PS5000A_CHANNEL_A"],
    'B': ps.PS5000A_CHANNEL["PS5000A_CHANNEL_B"],
    'C': ps.PS5000A_CHANNEL["PS5000A_CHANNEL_C"],
    'D': ps.PS5000A_CHANNEL["PS5000A_CHANNEL_D"],
}

COUPLING = {
    'AC': ps.PS5000A_COUPLING["PS5000A_AC"],
    'DC': ps.PS5000A_COUPLING["PS5000A_DC"],
}

TRIGGER_DIRECTIONS = {
    'rising': 2,  # PS5000A_RISING
    'falling': 3,  # PS5000A_FALLING
    'gate_high': 0,  # PS5000A_GATE_HIGH
    'gate_low': 1,  # PS5000A_GATE_LOW
}

# Resolution mapping
RESOLUTION_MAP = {
        "8BIT": ps.PS5000A_DEVICE_RESOLUTION["PS5000A_DR_8BIT"],
        "12BIT": ps.PS5000A_DEVICE_RESOLUTION["PS5000A_DR_12BIT"],
        "14BIT": ps.PS5000A_DEVICE_RESOLUTION["PS5000A_DR_14BIT"],
        "15BIT": ps.PS5000A_DEVICE_RESOLUTION["PS5000A_DR_15BIT"],
        "16BIT": ps.PS5000A_DEVICE_RESOLUTION["PS5000A_DR_16BIT"],
    }

class Picoscope:
    """
    A context manager wrapper for PicoScope 5000A series oscilloscopes.
    
    This class provides a high-level interface to the PicoScope, handling
    initialization, configuration, data acquisition, and cleanup automatically.
    """    
    def __init__(self, resolution: str = "12BIT"):
        """
        Initialize the Picoscope wrapper.
        
        Args:
            resolution: Device resolution ("8BIT", "12BIT", "14BIT", "15BIT", "16BIT")
        """
        self.chandle = ctypes.c_int16()
        self.status = {}
        self.max_adc = ctypes.c_int16()
        self.channel_ranges = {}  # Store configured channel ranges
        self.enabled_channels = set()
        # Last-issued simple-trigger config, keyed by kwarg name. Populated
        # by ``set_trigger`` so callers (e.g. ``VerificationTank.run_capture``)
        # can re-apply the same trigger with a modified ``delay_samples``
        # for advanced (post-trigger-delayed) captures.
        self._trigger_config: Optional[Dict[str, Union[str, float, int]]] = None
        self._is_open = False
        # Rapid-block state. ``_rapid_n_captures`` is the number of
        # segments the device memory has been divided into (also the
        # number of triggers ``run_block`` will wait for). ``None``
        # means the scope is still in single-segment mode.
        self._rapid_n_captures: Optional[int] = None
        self._rapid_max_samples_per_segment: Optional[int] = None


        if resolution not in RESOLUTION_MAP:
            raise ValueError(f"Invalid resolution: {resolution}. Must be one of {list(RESOLUTION_MAP.keys())}")

        self.resolution = RESOLUTION_MAP[resolution]

    def __enter__(self):
        """Context manager entry."""
        self.open_unit()
        return self
        
    def __exit__(self, exc_type, exc_val, exc_tb):
        """Context manager exit with cleanup."""
        self.close_unit()
        
    def open_unit(self):
        """
        Open connection to the PicoScope device.
        
        Raises:
            PicoscopeError: If the device cannot be opened or power issues occur.
        """
        if self._is_open:
            logger.warning("Device already open")
            return

        try:
            logger.info("Connecting to PicoScope (driver splash may appear)...")
            self.status["openunit"] = ps.ps5000aOpenUnit(
                ctypes.byref(self.chandle), None, self.resolution
            )
            assert_pico_ok(self.status["openunit"])
            
        except Exception as e:
            # Handle power source issues
            power_status = self.status["openunit"]
            if power_status in [286, 282]:  # Power supply issues
                logger.info("Attempting to change power source...")
                self.status["changePowerSource"] = ps.ps5000aChangePowerSource(
                    self.chandle, power_status
                )
                try:
                    assert_pico_ok(self.status["changePowerSource"])
                except Exception as power_error:
                    raise PicoscopeError(f"Failed to change power source: {power_error}")
            else:
                raise PicoscopeError(f"Failed to open PicoScope: {e}")
        
        # Get maximum ADC value
        self.status["maximumValue"] = ps.ps5000aMaximumValue(
            self.chandle, ctypes.byref(self.max_adc)
        )
        assert_pico_ok(self.status["maximumValue"])
        
        self._is_open = True
        logger.info(f"PicoScope opened successfully (handle: {self.chandle.value})")

    def get_unit_info(self) -> dict[str, str]:
        """Return the PicoScope's identification + calibration metadata.

        Uses ``ps5000aGetUnitInfo`` to pull the same fields that
        PicoScope 6 shows in its "About" panel. All values are stripped
        strings; unreadable fields default to ``""``.

        Returns:
            A dict with keys ``variant``, ``batch_and_serial``,
            ``cal_date``, ``hardware_version``, ``firmware_version_1``,
            ``firmware_version_2``, ``driver_version``.
        """
        if not self._is_open:
            raise PicoscopeError("Cannot read unit info: device not open")

        fields = {
            "driver_version":     PICO_INFO.get("PICO_DRIVER_VERSION"),
            "hardware_version":   PICO_INFO.get("PICO_HARDWARE_VERSION"),
            "variant":            PICO_INFO.get("PICO_VARIANT_INFO"),
            "batch_and_serial":   PICO_INFO.get("PICO_BATCH_AND_SERIAL"),
            "cal_date":           PICO_INFO.get("PICO_CAL_DATE"),
            "firmware_version_1": PICO_INFO.get("PICO_FIRMWARE_VERSION_1"),
            "firmware_version_2": PICO_INFO.get("PICO_FIRMWARE_VERSION_2"),
        }
        out: dict[str, str] = {}
        buf_len = 40
        buf = ctypes.create_string_buffer(buf_len)
        required = ctypes.c_int16(0)
        for name, info_code in fields.items():
            if info_code is None:
                out[name] = ""
                continue
            try:
                status = ps.ps5000aGetUnitInfo(
                    self.chandle, buf, ctypes.c_int16(buf_len),
                    ctypes.byref(required), ctypes.c_uint32(info_code),
                )
                assert_pico_ok(status)
                out[name] = buf.value.decode("utf-8", errors="replace").strip()
            except Exception as e:
                logger.debug("ps5000aGetUnitInfo(%s) failed: %s", name, e)
                out[name] = ""
        return out

    def close_unit(self):
        """
        Close connection to the PicoScope device.
        """
        if not self._is_open:
            return
            
        try:
            # Stop any running acquisition
            self.status["stop"] = ps.ps5000aStop(self.chandle)
            assert_pico_ok(self.status["stop"])
            
            # Close the unit
            self.status["close"] = ps.ps5000aCloseUnit(self.chandle)
            assert_pico_ok(self.status["close"])
            
            self._is_open = False
            logger.info("PicoScope closed successfully")
            
        except Exception as e:
            logger.error(f"Error closing PicoScope: {e}")
            
    def set_channel(self, 
                   channel: Literal['A', 'B', 'C', 'D'], 
                   enabled: bool = True,
                   range_mv: int = 1000, 
                   coupling: Literal['AC', 'DC'] = 'DC',
                   offset_v: float = 0.0):
        """
        Configure a channel on the PicoScope.
        
        Args:
            channel: Channel to configure ('A', 'B', 'C', 'D')
            enabled: Whether to enable the channel
            range_mv: Input range in millivolts (10, 20, 50, 100, 200, 500, 1000, 2000, 5000, 10000, 20000, 50000)
            coupling: Input coupling ('AC' or 'DC')
            offset_v: Analog offset in volts
            
        Raises:
            PicoscopeError: If channel configuration fails
        """
        if not self._is_open:
            raise PicoscopeError("Device not open. Use within a context manager or call open_unit() first.")
            
        if channel not in CHANNELS:
            raise ValueError(f"Invalid channel: {channel}. Must be one of {list(CHANNELS.keys())}")
            
        if range_mv not in RANGES_MV:
            raise ValueError(f"Invalid range: {range_mv}mV. Must be one of {list(RANGES_MV.keys())}")
            
        if coupling not in COUPLING:
            raise ValueError(f"Invalid coupling: {coupling}. Must be one of {list(COUPLING.keys())}")
        
        channel_enum = CHANNELS[channel]
        range_enum = RANGES_MV[range_mv]
        coupling_enum = COUPLING[coupling]
        
        try:
            self.status[f"setCh{channel}"] = ps.ps5000aSetChannel(
                self.chandle, 
                channel_enum, 
                int(enabled), 
                coupling_enum, 
                range_enum, 
                offset_v
            )
            assert_pico_ok(self.status[f"setCh{channel}"])
            
            if enabled:
                self.enabled_channels.add(channel)
                self.channel_ranges[channel] = range_enum
            else:
                self.enabled_channels.discard(channel)
                self.channel_ranges.pop(channel, None)
                
            logger.debug(f"Channel {channel} configured: {range_mv}mV, {coupling}, enabled={enabled}")
            
        except Exception as e:
            raise PicoscopeError(f"Failed to configure channel {channel}: {e}")
            
    def set_trigger(self, 
                   channel: Literal['A', 'B', 'C', 'D'],
                   threshold_mv: float,
                   direction: Literal['rising', 'falling', 'gate_high', 'gate_low'] = 'rising',
                   delay_samples: int = 0,
                   auto_trigger_ms: int = 5000):
        """
        Configure a simple trigger.
        
        Args:
            channel: Trigger channel ('A', 'B', 'C', 'D')
            threshold_mv: Trigger threshold in millivolts
            direction: Trigger direction ('rising', 'falling', 'gate_high', 'gate_low')
            delay_samples: Trigger delay in sample periods
            auto_trigger_ms: Auto trigger timeout in milliseconds
            
        Raises:
            PicoscopeError: If trigger configuration fails
        """
        if not self._is_open:
            raise PicoscopeError("Device not open. Use within a context manager or call open_unit() first.")
            
        if channel not in CHANNELS:
            raise ValueError(f"Invalid channel: {channel}. Must be one of {list(CHANNELS.keys())}")
            
        if channel not in self.channel_ranges:
            raise PicoscopeError(f"Channel {channel} must be configured before setting trigger")
            
        if direction not in TRIGGER_DIRECTIONS:
            raise ValueError(f"Invalid direction: {direction}. Must be one of {list(TRIGGER_DIRECTIONS.keys())}")
        
        channel_enum = CHANNELS[channel]
        direction_enum = TRIGGER_DIRECTIONS[direction]
        channel_range = self.channel_ranges[channel]
        
        # Convert threshold from mV to ADC counts
        threshold_adc = int(mV2adc(threshold_mv, channel_range, self.max_adc))
        
        try:
            self.status["trigger"] = ps.ps5000aSetSimpleTrigger(
                self.chandle,
                1,  # enabled
                channel_enum,
                threshold_adc,
                direction_enum,
                delay_samples,
                auto_trigger_ms
            )
            assert_pico_ok(self.status["trigger"])

            # Remember these settings so we can re-issue the trigger with
            # a different delay without the caller having to re-supply
            # threshold/direction/auto_trigger_ms.
            self._trigger_config = {
                "channel": channel,
                "threshold_mv": threshold_mv,
                "direction": direction,
                "delay_samples": delay_samples,
                "auto_trigger_ms": auto_trigger_ms,
            }

            logger.debug(f"Trigger configured: Channel {channel}, {threshold_mv}mV, {direction}")
            
        except Exception as e:
            raise PicoscopeError(f"Failed to configure trigger: {e}")

    def set_trigger_delay(self, delay_samples: int):
        """Re-apply the current trigger with a new ``delay_samples`` value.

        The scope's simple-trigger ``delay_samples`` field shifts the
        capture start to a specified number of sample periods *after*
        the trigger event fires. This helper preserves the channel /
        threshold / direction / auto_trigger settings from the most
        recent ``set_trigger`` call so only the delay changes.

        Raises:
            PicoscopeError: If no trigger has been configured yet.
        """
        if self._trigger_config is None:
            raise PicoscopeError(
                "No trigger has been configured yet; call set_trigger first."
            )
        cfg = dict(self._trigger_config)
        cfg["delay_samples"] = int(delay_samples)
        self.set_trigger(**cfg)
            
    def get_timebase_info(self, timebase: int, max_samples: int) -> Tuple[float, int]:
        """
        Get timebase information.
        
        Args:
            timebase: Timebase index
            max_samples: Maximum number of samples
            
        Returns:
            Tuple of (time_interval_ns, max_samples_available)
            
        Raises:
            PicoscopeError: If timebase query fails
        """
        if not self._is_open:
            raise PicoscopeError("Device not open. Use within a context manager or call open_unit() first.")
            
        time_interval_ns = ctypes.c_float()
        returned_max_samples = ctypes.c_int32()
        
        try:
            self.status["getTimebase2"] = ps.ps5000aGetTimebase2(
                self.chandle,
                timebase,
                max_samples,
                ctypes.byref(time_interval_ns),
                ctypes.byref(returned_max_samples),
                0  # segment index
            )
            assert_pico_ok(self.status["getTimebase2"])
            
            return time_interval_ns.value, returned_max_samples.value
            
        except Exception as e:
            raise PicoscopeError(f"Failed to get timebase info: {e}")

    def find_timebase(self,
                      sampling_interval_ns: float,
                      max_timebase: int = 40) -> Tuple[int, float]:
        """Find the timebase whose actual sampling interval is closest to
        the requested value.

        Queries the device via ``ps5000aGetTimebase2`` so the returned
        interval is what the scope will actually deliver at the current
        resolution / channel configuration. Not every timebase index is
        valid for every configuration, so invalid entries are skipped.

        Args:
            sampling_interval_ns: Desired interval between samples in ns.
            max_timebase: Upper bound of the search. Default 40 covers
                the range from a few ns up to ~milliseconds.

        Returns:
            ``(timebase, actual_interval_ns)`` — the timebase index to
            pass to ``run_block`` / ``get_data`` and the actual sampling
            interval the scope will use for it.

        Raises:
            PicoscopeError: If no valid timebase can be found.
        """
        if sampling_interval_ns <= 0:
            raise ValueError("sampling_interval_ns must be positive")

        best_tb: Optional[int] = None
        best_interval: Optional[float] = None
        best_error = float("inf")
        prev_interval = -1.0

        for tb in range(max_timebase + 1):
            try:
                interval, _ = self.get_timebase_info(tb, max_samples=1)
            except PicoscopeError:
                continue
            if interval <= 0:
                continue
            err = abs(interval - sampling_interval_ns)
            if err < best_error:
                best_error = err
                best_tb = tb
                best_interval = interval
            # Intervals grow monotonically with timebase; once we're past
            # the target and moving further away, further indices can't
            # improve the fit.
            if interval > sampling_interval_ns and interval > prev_interval and err >= best_error:
                # We overshot and the error is no longer improving.
                break
            prev_interval = interval

        if best_tb is None or best_interval is None:
            raise PicoscopeError(
                f"No valid timebase found for {sampling_interval_ns} ns "
                f"(searched 0..{max_timebase})"
            )

        logger.debug(
            "Timebase %d selected for %.3f ns request "
            "(actual: %.3f ns, error: %.3f ns)",
            best_tb, sampling_interval_ns, best_interval,
            abs(best_interval - sampling_interval_ns),
        )
        return best_tb, best_interval

    def plan_capture(self,
                     sampling_interval_ns: float,
                     time_start_s: float,
                     time_stop_s: float,
                     max_timebase: int = 40) -> Dict[str, Union[int, float]]:
        """Resolve a time-based capture request to concrete scope settings.

        The window is specified as a time range *relative to the trigger*::

            trigger event at t = 0
            capture:  t = time_start_s ... time_stop_s

        - ``time_start_s < 0`` → conventional pre-trigger capture; the
          scope buffers samples from ``time_start_s`` up to the trigger
          and continues to ``time_stop_s``.
        - ``time_start_s >= 0`` → advanced-trigger capture; the scope's
          ``delay_samples`` field shifts the capture start to
          ``time_start_s`` after the trigger event, so ``pre_trigger_samples``
          is zero and ``post_trigger_samples`` covers the full window.

        Because the scope can only deliver discrete sampling intervals
        and integer sample counts, the returned window may differ from
        the request; the actual values are in the ``time_start_s`` /
        ``time_stop_s`` / ``sampling_interval_ns`` keys.

        Args:
            sampling_interval_ns: Desired time between samples in ns.
            time_start_s: Start of the capture window, relative to the
                trigger. Negative → pre-trigger, positive → delayed.
            time_stop_s: End of the capture window, relative to the
                trigger. Must be greater than ``time_start_s``.
            max_timebase: Search bound forwarded to ``find_timebase``.

        Returns:
            Dict with keys:
              - ``timebase`` (int): index to pass to ``run_block``.
              - ``pre_trigger_samples`` (int): sample count before trigger.
              - ``post_trigger_samples`` (int): sample count after the
                capture start (which is trigger + delay).
              - ``delay_samples`` (int): trigger-to-capture-start delay.
              - ``sampling_interval_ns`` (float): actual scope interval.
              - ``time_start_s`` (float): actual capture start relative to trigger.
              - ``time_stop_s`` (float): actual capture end relative to trigger.
        """
        if time_stop_s <= time_start_s:
            raise ValueError("time_stop_s must be greater than time_start_s")

        timebase, actual_interval_ns = self.find_timebase(
            sampling_interval_ns, max_timebase=max_timebase
        )
        interval_s = actual_interval_ns * 1e-9

        if time_start_s < 0:
            pre_samples = int(round(-time_start_s / interval_s))
            delay_samples = 0
            # post-trigger covers 0 .. time_stop_s (clamped to >= 0).
            post_samples = int(round(max(time_stop_s, 0.0) / interval_s))
            actual_start_s = -pre_samples * interval_s
            actual_stop_s = post_samples * interval_s
        else:
            pre_samples = 0
            delay_samples = int(round(time_start_s / interval_s))
            post_samples = int(round((time_stop_s - time_start_s) / interval_s))
            actual_start_s = delay_samples * interval_s
            actual_stop_s = (delay_samples + post_samples) * interval_s

        # ps5000aRunBlock requires at least 1 sample total.
        if pre_samples + post_samples < 1:
            post_samples = 1
            actual_stop_s = actual_start_s + interval_s

        return {
            "timebase": timebase,
            "pre_trigger_samples": pre_samples,
            "post_trigger_samples": post_samples,
            "delay_samples": delay_samples,
            "sampling_interval_ns": actual_interval_ns,
            "time_start_s": actual_start_s,
            "time_stop_s": actual_stop_s,
        }

    def run_block(self, 
                 pre_trigger_samples: int, 
                 post_trigger_samples: int, 
                 timebase: int = 8):
        """
        Start block mode data capture.
        
        Args:
            pre_trigger_samples: Number of samples before trigger
            post_trigger_samples: Number of samples after trigger
            timebase: Timebase index (determines sampling rate)
            
        Raises:
            PicoscopeError: If block capture fails to start
        """
        if not self._is_open:
            raise PicoscopeError("Device not open. Use within a context manager or call open_unit() first.")
            
        try:
            self.status["runBlock"] = ps.ps5000aRunBlock(
                self.chandle,
                pre_trigger_samples,
                post_trigger_samples,
                timebase,
                None,  # time indisposed
                0,     # segment index
                None,  # lpReady callback
                None   # pParameter
            )
            assert_pico_ok(self.status["runBlock"])
            
            logger.debug(f"Block capture started: {pre_trigger_samples + post_trigger_samples} samples")
            
        except Exception as e:
            raise PicoscopeError(f"Failed to start block capture: {e}")
            
    def wait_ready(self, timeout_s: Optional[float] = None, poll_interval_s: float = 0.005,
                   stop_event=None) -> bool:
        """
        Wait for data capture to complete.

        Args:
            timeout_s: Maximum time to wait for the capture to complete, in
                seconds. If ``None``, wait indefinitely. If the scope was set
                up with a non-zero ``auto_trigger_ms`` value, the scope will
                auto-trigger before this timeout expires, and this method
                will return True on the auto-triggered capture.
            poll_interval_s: Delay between ``ps5000aIsReady`` polls.
            stop_event: Optional ``threading.Event``; once set, stop
                waiting and return False (e.g. the operator aborted).

        Returns:
            True if the capture completed before the timeout, False if
            *timeout_s* elapsed or *stop_event* was set first.

        Raises:
            PicoscopeError: If ready check fails.
        """
        if not self._is_open:
            raise PicoscopeError("Device not open. Use within a context manager or call open_unit() first.")

        ready = ctypes.c_int16(0)
        check = ctypes.c_int16(0)
        deadline = None if timeout_s is None else time.monotonic() + timeout_s

        try:
            while ready.value == check.value:
                self.status["isReady"] = ps.ps5000aIsReady(self.chandle, ctypes.byref(ready))
                assert_pico_ok(self.status["isReady"])
                if ready.value != check.value:
                    break
                if stop_event is not None and stop_event.is_set():
                    logger.debug("Picoscope wait_ready stopped by stop_event")
                    return False
                if deadline is not None and time.monotonic() >= deadline:
                    logger.warning("Picoscope wait_ready timed out after %.3f s", timeout_s)
                    return False
                time.sleep(poll_interval_s)

            logger.debug("Data capture completed")
            return True

        except Exception as e:
            raise PicoscopeError(f"Error waiting for ready: {e}")
            
    def get_data(self, max_samples: int, timebase: int) -> Dict[str, np.ndarray]:
        """
        Retrieve captured data from all enabled channels.
        
        Args:
            max_samples: Maximum number of samples to retrieve
            timebase: Timebase used for capture (for time array generation)
            
        Returns:
            Dictionary containing data arrays for each enabled channel plus time array
            Keys: 'A', 'B', 'C', 'D' (for enabled channels), 'time'
            
        Raises:
            PicoscopeError: If data retrieval fails
        """
        if not self._is_open:
            raise PicoscopeError("Device not open. Use within a context manager or call open_unit() first.")
            
        if not self.enabled_channels:
            raise PicoscopeError("No channels enabled for data capture")
            
        # Create buffers and set data buffer locations
        buffers = {}
        
        for channel in self.enabled_channels:
            channel_enum = CHANNELS[channel]
            
            # Create max and min buffers (min not used in this example)
            buffer_max = (ctypes.c_int16 * max_samples)()
            buffer_min = (ctypes.c_int16 * max_samples)()
            
            # Set data buffer location
            try:
                self.status[f"setDataBuffers{channel}"] = ps.ps5000aSetDataBuffers(
                    self.chandle,
                    channel_enum,
                    ctypes.byref(buffer_max),
                    ctypes.byref(buffer_min),
                    max_samples,
                    0,  # segment index
                    0   # ratio mode (no downsampling)
                )
                assert_pico_ok(self.status[f"setDataBuffers{channel}"])
                
                buffers[channel] = {
                    'max': buffer_max,
                    'min': buffer_min,
                    'range': self.channel_ranges[channel]
                }
                
            except Exception as e:
                raise PicoscopeError(f"Failed to set data buffer for channel {channel}: {e}")
        
        # Retrieve data
        overflow = ctypes.c_int16()
        c_max_samples = ctypes.c_int32(max_samples)
        
        try:
            self.status["getValues"] = ps.ps5000aGetValues(
                self.chandle,
                0,  # start index
                ctypes.byref(c_max_samples),
                0,  # downsample ratio
                0,  # downsample ratio mode
                0,  # segment index
                ctypes.byref(overflow)
            )
            assert_pico_ok(self.status["getValues"])
            
        except Exception as e:
            raise PicoscopeError(f"Failed to retrieve data: {e}")
        
        # Convert ADC counts to mV and create result dictionary
        result = {}
        
        for channel in self.enabled_channels:
            buffer_data = buffers[channel]
            adc_data = buffer_data['max']
            channel_range = buffer_data['range']
            
            # Convert to mV
            mv_data = adc2mV(adc_data, channel_range, self.max_adc)
            result[channel] = np.array(mv_data)
        
        # Create time array
        time_interval_ns, _ = self.get_timebase_info(timebase, max_samples)
        time_array = np.linspace(0, (c_max_samples.value - 1) * time_interval_ns, c_max_samples.value)
        result['time'] = time_array
        
        logger.debug(f"Retrieved {c_max_samples.value} samples from {len(self.enabled_channels)} channels")
        
        return result
        
    def capture_data(self, 
                    pre_trigger_samples: int = 2500,
                    post_trigger_samples: int = 10000,
                    timebase: int = 8) -> Dict[str, np.ndarray]:
        """
        Convenience method to run a complete data capture sequence.
        
        Args:
            pre_trigger_samples: Number of samples before trigger
            post_trigger_samples: Number of samples after trigger  
            timebase: Timebase index (determines sampling rate)
            
        Returns:
            Dictionary containing data arrays for each enabled channel plus time array
            
        Raises:
            PicoscopeError: If capture sequence fails
        """
        max_samples = pre_trigger_samples + post_trigger_samples
        
        # Start capture
        self.run_block(pre_trigger_samples, post_trigger_samples, timebase)
        
        # Wait for completion
        self.wait_ready()
        
        # Retrieve data
        return self.get_data(max_samples, timebase)

    # ------------------------------------------------------------------
    # Rapid-block mode
    # ------------------------------------------------------------------
    def get_max_segments(self) -> int:
        """Return the maximum number of memory segments the device supports.

        The exact number depends on the current device resolution.
        """
        if not self._is_open:
            raise PicoscopeError(
                "Device not open. Use within a context manager or call open_unit() first."
            )
        max_segments = ctypes.c_uint32(0)
        try:
            self.status["getMaxSegments"] = ps.ps5000aGetMaxSegments(
                self.chandle, ctypes.byref(max_segments)
            )
            assert_pico_ok(self.status["getMaxSegments"])
        except Exception as e:
            raise PicoscopeError(f"Failed to query max segments: {e}")
        return max_segments.value

    def configure_rapid_block(self, n_captures: int) -> int:
        """Split device memory into ``n_captures`` segments for rapid-block mode.

        In rapid-block mode, ``run_block`` arms the scope for
        ``n_captures`` triggers; each trigger fills the next segment.
        Call ``get_data_rapid`` after ``wait_ready`` returns to retrieve
        the segments in a single bulk transfer.

        Args:
            n_captures: Number of segments (== number of triggers to wait
                for). Must be >= 1 and <= ``get_max_segments()``.

        Returns:
            The maximum sample count per segment for the given ``n_captures``.
            Your capture size (``pre + post``) must not exceed this.

        Raises:
            PicoscopeError: If segmentation fails.
            ValueError: If ``n_captures`` is out of range.
        """
        if not self._is_open:
            raise PicoscopeError(
                "Device not open. Use within a context manager or call open_unit() first."
            )
        if n_captures < 1:
            raise ValueError("n_captures must be >= 1")
        max_segments = self.get_max_segments()
        if n_captures > max_segments:
            raise ValueError(
                f"n_captures={n_captures} exceeds device max_segments={max_segments} "
                "for the current resolution"
            )

        max_samples = ctypes.c_int32(0)
        try:
            self.status["memorySegments"] = ps.ps5000aMemorySegments(
                self.chandle, n_captures, ctypes.byref(max_samples)
            )
            assert_pico_ok(self.status["memorySegments"])
            self.status["setNoOfCaptures"] = ps.ps5000aSetNoOfCaptures(
                self.chandle, n_captures
            )
            assert_pico_ok(self.status["setNoOfCaptures"])
        except Exception as e:
            raise PicoscopeError(f"Failed to configure rapid block: {e}")

        self._rapid_n_captures = n_captures
        self._rapid_max_samples_per_segment = max_samples.value
        logger.debug(
            "Rapid-block mode: %d segments, max %d samples/segment",
            n_captures, max_samples.value,
        )
        return max_samples.value

    def get_no_of_captures(self) -> int:
        """Return how many rapid-block segments were captured.

        Only valid after the run has completed (``wait_ready``) or been
        interrupted with :meth:`stop`; mid-run values are undefined.
        """
        n = ctypes.c_uint32(0)
        self.status["getNoOfCaptures"] = ps.ps5000aGetNoOfCaptures(
            self.chandle, ctypes.byref(n)
        )
        assert_pico_ok(self.status["getNoOfCaptures"])
        return n.value

    def reset_rapid_block(self):
        """Reset the device to a single memory segment (regular block mode)."""
        if not self._is_open:
            return
        max_samples = ctypes.c_int32(0)
        try:
            self.status["memorySegments"] = ps.ps5000aMemorySegments(
                self.chandle, 1, ctypes.byref(max_samples)
            )
            assert_pico_ok(self.status["memorySegments"])
            self.status["setNoOfCaptures"] = ps.ps5000aSetNoOfCaptures(self.chandle, 1)
            assert_pico_ok(self.status["setNoOfCaptures"])
        except Exception as e:
            raise PicoscopeError(f"Failed to reset rapid block: {e}")
        self._rapid_n_captures = None
        self._rapid_max_samples_per_segment = None

    def get_data_rapid(self,
                       samples_per_segment: int,
                       timebase: int,
                       from_segment: int = 0,
                       to_segment: Optional[int] = None) -> Dict[str, np.ndarray]:
        """Retrieve captured segments from a rapid-block acquisition.

        Uses ``ps5000aGetValuesBulk`` to transfer all requested segments
        in a single call. Returned per-channel arrays have shape
        ``(n_segments, samples_per_segment)``.

        Args:
            samples_per_segment: Sample count for each segment (matches
                ``pre + post`` from ``run_block``).
            timebase: Timebase used for the capture (only used to
                generate the shared time axis).
            from_segment: First segment index to retrieve (inclusive).
            to_segment: Last segment index to retrieve (inclusive). If
                ``None``, retrieves through the last configured segment.

        Returns:
            Dict with keys:
              - ``'time'``: 1-D time axis (ns), shared by all segments.
              - one entry per enabled channel: 2-D ndarray (segments, samples) in mV.
              - ``'overflow'``: 1-D int16 array, one entry per segment.

        Raises:
            PicoscopeError: If retrieval fails.
        """
        if not self._is_open:
            raise PicoscopeError(
                "Device not open. Use within a context manager or call open_unit() first."
            )
        if self._rapid_n_captures is None:
            raise PicoscopeError(
                "Rapid-block mode not configured. Call configure_rapid_block() first."
            )
        if not self.enabled_channels:
            raise PicoscopeError("No channels enabled for data capture")

        if to_segment is None:
            to_segment = self._rapid_n_captures - 1
        if from_segment < 0 or to_segment >= self._rapid_n_captures or from_segment > to_segment:
            raise ValueError(
                f"Invalid segment range {from_segment}..{to_segment} "
                f"for {self._rapid_n_captures} configured segments"
            )
        n_seg = to_segment - from_segment + 1

        if (self._rapid_max_samples_per_segment is not None
                and samples_per_segment > self._rapid_max_samples_per_segment):
            raise PicoscopeError(
                f"samples_per_segment={samples_per_segment} exceeds "
                f"max_samples_per_segment={self._rapid_max_samples_per_segment}"
            )

        # Allocate one 2-D buffer per channel and register each segment
        # slice with the driver via ps5000aSetDataBuffer (segment-indexed).
        BufferType = ctypes.c_int16 * samples_per_segment
        channel_buffers: Dict[str, np.ndarray] = {}
        # Hold ctypes references so they don't get GC'd before GetValuesBulk.
        _hold: list = []
        try:
            for channel in sorted(self.enabled_channels):
                channel_enum = CHANNELS[channel]
                arr = np.zeros((n_seg, samples_per_segment), dtype=np.int16)
                channel_buffers[channel] = arr
                for i, seg_idx in enumerate(range(from_segment, to_segment + 1)):
                    seg_buf = BufferType.from_buffer(arr[i])
                    _hold.append(seg_buf)
                    self.status[f"setDataBuffer{channel}_{seg_idx}"] = ps.ps5000aSetDataBuffer(
                        self.chandle,
                        channel_enum,
                        ctypes.byref(seg_buf),
                        samples_per_segment,
                        seg_idx,
                        0,  # ratio mode (no downsampling)
                    )
                    assert_pico_ok(self.status[f"setDataBuffer{channel}_{seg_idx}"])
        except Exception as e:
            raise PicoscopeError(f"Failed to set rapid-block data buffer: {e}")

        overflow_arr = (ctypes.c_int16 * n_seg)()
        n_samples = ctypes.c_uint32(samples_per_segment)
        try:
            self.status["getValuesBulk"] = ps.ps5000aGetValuesBulk(
                self.chandle,
                ctypes.byref(n_samples),
                from_segment,
                to_segment,
                0,  # downsample ratio
                0,  # downsample ratio mode
                ctypes.byref(overflow_arr),
            )
            assert_pico_ok(self.status["getValuesBulk"])
        except Exception as e:
            raise PicoscopeError(f"Failed to retrieve rapid-block data: {e}")

        actual_samples = n_samples.value
        result: Dict[str, np.ndarray] = {}
        for channel, arr in channel_buffers.items():
            channel_range = self.channel_ranges[channel]
            # Truncate to actual sample count and convert ADC counts to mV.
            trimmed = arr[:, :actual_samples]
            # adc2mV expects a 1-D iterable; vectorize with numpy directly:
            #   mv = adc * range_v / max_adc * 1000
            range_mv = _range_enum_to_mv(channel_range)
            result[channel] = trimmed.astype(np.float64) * (range_mv / float(self.max_adc.value))

        time_interval_ns, _ = self.get_timebase_info(timebase, samples_per_segment)
        result["time"] = np.linspace(0, (actual_samples - 1) * time_interval_ns, actual_samples)
        result["overflow"] = np.frombuffer(overflow_arr, dtype=np.int16).copy()

        logger.debug(
            "Rapid-block retrieved %d segments x %d samples from %d channels",
            n_seg, actual_samples, len(self.enabled_channels),
        )
        return result

    def stop(self):
        """
        Stop any running data capture.
        
        Raises:
            PicoscopeError: If stop operation fails
        """
        if not self._is_open:
            return
            
        try:
            self.status["stop"] = ps.ps5000aStop(self.chandle)
            assert_pico_ok(self.status["stop"])
            logger.debug("Data capture stopped")
            
        except Exception as e:
            raise PicoscopeError(f"Failed to stop capture: {e}")
        
