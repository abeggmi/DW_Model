import numpy as np
import sys
import scipy.signal as signal
import math
import matplotlib.pyplot as plt

def acdc(self, current_data):   
    checkPos = np.any(current_data > 0.1)
    checkNeg = np.any(current_data < -0.1)
    self.CurrentSign.append(int(checkPos and checkNeg))
    if self.condition_dict['AON'] == 1 and len(self.CurrentSign) > 5 and sum(self.CurrentSign[-5:]) >= 1 and self.condition_dict['IMO'] == 0:
        self.condition_dict['IMO'] = 2   #AC
    elif self.condition_dict['AON'] == 1 and len(self.CurrentSign) > 5 and sum(self.CurrentSign[-5:]) < 1 and self.condition_dict['IMO'] == 0:
        self.condition_dict['IMO'] = 1   #DC

def polarity(self):   #NUR WENN DC, pos/neg relevant nach Arc On
    if self.condition_dict['AON'] == 1 and self.meanVoltage[-1] > 0.1 and self.condition_dict['POL'] == 0:
        self.condition_dict['POL'] = 1            
    elif self.condition_dict['AON'] == 1 and self.meanVoltage[-1] < 0.1 and self.condition_dict['POL'] == 0:
        self.condition_dict['POL'] = 2

def _remove_dc(signal, checked_size_limit=-1):
    # remove dc from the given array, optionally limited in size
    assert checked_size_limit <= len(signal), "weld_stats._remove_dc requires checked_size_limit <= array length"
    if checked_size_limit > 0:
        signal = signal[-checked_size_limit:]
    dc_value = np.mean(signal)
    signal = signal - dc_value

    return signal, dc_value

def goertzel(signal: list[float], N: int, fs: float, f: float, f_step: float):
    zoomRange = fs / N
    f_start = f - zoomRange
    f_end = f + zoomRange
    nrOfTargetFreqs = int((f_end - f_start) / f_step)
    targetFreqs = np.linspace(f_start, f_end, num=nrOfTargetFreqs, endpoint=True)
    powers = np.zeros(nrOfTargetFreqs)
    
    for k, f_temp in enumerate(targetFreqs):
        omega = 2.0 * math.pi * f_temp / fs
        coeff = 2 * math.cos(omega)
        s_prev= 0.0
        s_prev2 = 0.0

        for n in range(N):
            s = signal[n] + coeff * s_prev - s_prev2
            s_prev2 = s_prev
            s_prev = s

        real_part = s_prev * math.cos(omega) - s_prev2
        imag_part = s_prev * math.sin(omega)

        powers[k] = real_part**2 + imag_part**2

    max_index = np.argmax(powers)
    
    maxPower = powers[max_index]
    f_max = targetFreqs[max_index]

    return f_max

def pulsing(self, voltage_data, current_data):
    """
    Algorithm to obtain parameters of pulsed TIG welding
    """
    chunk_size = 1000
    f_samples = 40e3
    min_size_required = 320000  # 40000Hz * 8s (= sample rate * (max time for one signal period))
    downsample_factor = 10
    fft_size = 2048

    if self.condition_dict['AON'] == 1 and (self.chunks_processed - self.ASATime) > 300:
        self.PulsCurrentBuffer.extend(current_data[-chunk_size:])
        self.PulsVoltageBuffer.extend(voltage_data[-chunk_size:])

        if len(self.PulsCurrentBuffer) >= min_size_required and (self.condition_dict['PFR'] == 0.0 or chunk_size * (self.chunks_processed - self.ASATime - 300) - self._pulse_calc_index >= f_samples / self.condition_dict['PFR']):  # update first time or once per pulse

            voltage_dec = signal.decimate(self.PulsVoltageBuffer[-downsample_factor * downsample_factor * fft_size:], downsample_factor, 1, ftype='fir')
            current_dec = signal.decimate(self.PulsCurrentBuffer[-downsample_factor * downsample_factor * fft_size:], downsample_factor, 1, ftype='fir')

            voltage_low_res = signal.decimate(voltage_dec, downsample_factor, 1, ftype='fir')
            current_low_res = signal.decimate(current_dec, downsample_factor, 1, ftype='fir')

            current_low_res, _ = _remove_dc(current_low_res)  # reduce array by its average

            current_low_res = current_low_res * signal.windows.blackman(fft_size)  # prepare current data for fft analysis

            fft_output = np.fft.fft(current_low_res)
            fft_freq = np.fft.fftfreq(fft_size, 1/400.)
            max_index = np.argmax(np.abs(fft_output[:fft_size//2]))
            max_freq = fft_freq[max_index]

            if max_freq < 10.0:
                data_array = current_low_res
                refinement_frequency = 400.0
            else:
                data_array, _ = _remove_dc(current_dec)
                refinement_frequency = 4000.0

            data_array = current_low_res
            refinement_frequency = 400.0

            f_max = goertzel(data_array, fft_size, refinement_frequency, max_freq, 0.01)

            if f_max >= 0.5:

                # cut out one period of the signal
                T = 1.0 / f_max
                N = int(f_samples / downsample_factor * T)

                voltage_pulse, voltage_dc = _remove_dc(voltage_dec, N)
                current_pulse, current_dc = _remove_dc(current_dec, N)

                PT1 = len(current_pulse[current_pulse>0]) / (f_samples / downsample_factor)
                PT2 = len(current_pulse[current_pulse<0]) / (f_samples / downsample_factor)
                PI1 = round(np.average(current_pulse[current_pulse>0]) + current_dc, 2)
                PI2 = round(np.average(current_pulse[current_pulse<0]) + current_dc, 2)
                PV1 = round(np.average(voltage_pulse[voltage_pulse>0]) + voltage_dc, 2)
                PV2 = round(np.average(voltage_pulse[voltage_pulse<0]) + voltage_dc, 2)

                frequency_changed = False
                frequency = round(f_max, 1)
                if frequency != self.condition_dict['PFR']:
                    frequency_changed = True  # first calculation or frequency changed

                self.condition_dict['PFR'] = frequency
                self.condition_dict['PT1'] = PT1
                self.condition_dict['PT2'] = PT2
                self.condition_dict['PI1'] = PI1
                self.condition_dict['PI2'] = PI2
                self.condition_dict['PV1'] = PV1
                self.condition_dict['PV2'] = PV2

                low_pulse_mask = current_pulse < 0
                low_pulse_regions = separate_regions(current_pulse, low_pulse_mask)
                high_pulse_regions = separate_regions(current_pulse, ~low_pulse_mask)
                index_reduction = 0
                offset = None

                if not low_pulse_mask[-1]:  # pulse form: --___--
                    offset = sum(map(len, high_pulse_regions[1:]))

                elif frequency_changed:  # pulse form: __----__, only processed in first interaction of that frequency
                    offset = N - len(low_pulse_regions[0])

                if offset is not None:

                    index_reduction = offset * downsample_factor  # target pulse form: ----____

                    self._pulse_calc_index = chunk_size * (self.chunks_processed - self.ASATime - 300) - index_reduction
                    self._pulse_center_flank_index = len(current_pulse[current_pulse>0]) * downsample_factor
                    if frequency_changed:
                        self._expected_pulse_form = np.array(self.PulsVoltageBuffer[self._pulse_calc_index - N * downsample_factor : self._pulse_calc_index])
                    elif self.condition_dict['TUR'] == 0:
                        self._expected_pulse_form = 0.9 * self._expected_pulse_form + 0.1 * np.array(self.PulsVoltageBuffer[self._pulse_calc_index - len(self._expected_pulse_form) : self._pulse_calc_index])

                    self.kmeansFlag = 1


def pulsing_old(self, voltage_data, current_data):
    # Parameters
    eps_current = 0.025  # Threshold for detecting flat regions in current
    eps_voltage = 0.05  # Threshold for detecting flat regions in voltage
    slope_current = 0.01
    denoise_length = 30  # Length of the blur filter for smoothing
    downsampling_factor = 1  # Downsampling factor for voltage data

    # Define blur filter
    blur_filter = np.ones(denoise_length) / denoise_length

    # State 1: Listening (Buffering)
    #pulsing = 1 if np.max(self.meanCurrentAbs[-10:]) - np.min(self.meanCurrentAbs[-10:]) > 5 and self.condition_dict['IMO'] == 1 else 0

    if self.condition_dict['AON'] == 1 and (self.chunks_processed - self.ASATime) > 300 and self.kmeansFlag == 0 and (self.pulsing == 1 or self.pulsing == 0):

        # Append current_data and voltage_data to buffers
        self.PulsCurrentBuffer.extend(current_data[-1000:])
        self.PulsVoltageBuffer.extend(voltage_data[-1000:])
        if len(self.PulsCurrentBuffer) >= 10000 and self.kmeansFlag == 0:
            self.pulsing = 1 if np.max(self.PulsCurrentBuffer) - np.min(self.PulsCurrentBuffer) > 20 else 2
            print('Pulsing state:', self.pulsing)
        
        # Check if buffer has enough data
        if len(self.PulsCurrentBuffer) >= 50000 and self.kmeansFlag == 0 and self.pulsing == 1:
            
            std_current = np.std(self.PulsCurrentBuffer)
            self.pulsing = 1 if std_current > 2.0 else 0

            #pulsing = 1 if np.max(self.PulsCurrentBuffer) - np.min(self.PulsCurrentBuffer) > 20 else 0
            #if self.pulsing == 0:
            #    return
            # Extract the last 100000 data points
            np.set_printoptions(threshold=sys.maxsize)
            current_buffer = np.array(self.PulsCurrentBuffer[-50000:][::downsampling_factor])
            voltage_buffer = np.array(self.PulsVoltageBuffer[-50000:][::downsampling_factor])
            # Compute threshold for current
            thresh = np.mean(current_buffer)
            self.thresh = thresh  # Store thresh for running mode
            sampling_interval = 0.000025

            # Detect crossings
            above_thresh = current_buffer > self.thresh
            crossings = np.diff(above_thresh.astype(int))

            all_crossings = np.where(crossings != 0)[0] + 1  # All crossing indices

            if all_crossings.size >= 2:
                first_crossing = all_crossings[0]
                last_crossing = all_crossings[-1]

                # Trim the buffers to keep data between first and last crossing
                current_buffer = current_buffer[first_crossing:last_crossing]
                voltage_buffer = voltage_buffer[first_crossing:last_crossing]

                # Re-detect crossings on the trimmed buffer
                above_thresh = current_buffer > thresh
                crossings = np.diff(above_thresh.astype(int))
            else:
                # If less than two crossings, retain the entire buffer
                # This avoids having an incomplete pulse
                pass  # Optionally, you can decide to skip processing
            
            # Identify indices of rising and falling edges
            rising_indices = np.where(crossings == 1)[0] + 1  # Crossing from below to above threshold
            falling_indices = np.where(crossings == -1)[0] + 1  # Crossing from above to below threshold

            # Handle the case where the signal starts above threshold
            if above_thresh[0]:
                rising_indices = np.insert(rising_indices, 0, 0)

            # Handle the case where the signal ends above threshold
            if above_thresh[-1]:
                falling_indices = np.append(falling_indices, len(above_thresh) - 1)

            # Ensure rising and falling edges are paired
            min_length = min(len(rising_indices), len(falling_indices))
            rising_indices = rising_indices[:min_length]
            falling_indices = falling_indices[:min_length]
            # Calculate high durations (PT1)
            high_durations_samples = falling_indices - rising_indices
            high_durations_seconds = high_durations_samples * sampling_interval

            # Calculate low durations (PT2)
            if len(falling_indices) > 1:
                low_durations_samples = rising_indices[1:] - falling_indices[:-1]
                low_durations_seconds = low_durations_samples * sampling_interval
            else:
                low_durations_seconds = np.array([])
                
            # Compute PT1 and PT2
            PT1 = downsampling_factor*np.mean(high_durations_seconds) if len(high_durations_seconds) > 0 else 0
            PT2 = downsampling_factor*np.mean(low_durations_seconds) if len(low_durations_seconds) > 0 else 0
            #print(PT1,PT2)
            # Update condition_dict
            self.condition_dict['PT1'] = float(round(PT1, 5))
            self.condition_dict['PT2'] = float(round(PT2, 5))

            # Create mask where current data is above the threshold
            mask = current_buffer > thresh

            # Segment data into high and low pulses
            current_high = separate_regions(current_buffer, mask)
            current_low = separate_regions(current_buffer, ~mask)

            voltage_high = separate_regions(voltage_buffer, mask)
            voltage_low = separate_regions(voltage_buffer, ~mask)

           # Compute PI1
            PI1_new = compute_plateau_mean(current_high, blur_filter, eps_current, denoise_length)
            if PI1_new is not None:
                PI1 = PI1_new
            else:
                PI1 = 0

            # Compute PI2
            PI2_new = compute_plateau_mean(current_low, blur_filter, eps_current, denoise_length)
            if PI2_new is not None:
                PI2 = PI2_new
            else:
                PI2 = 0

            # Compute PV1
            PV1_new = compute_plateau_mean(voltage_high, blur_filter, eps_voltage, denoise_length)
            if PV1_new is not None:
                PV1 = PV1_new
            else:
                PV1 = 0

            # Compute PV2
            PV2_new = compute_plateau_mean(voltage_low, blur_filter, eps_voltage, denoise_length)
            if PV2_new is not None:
                PV2 = PV2_new
            else:
                PV2 = 0

            # Update condition_dict with the final values
            self.condition_dict['PI1'] = float(round(PI1, 2))
            self.condition_dict['PI2'] = float(round(PI2, 2))
            self.condition_dict['PV1'] = float(round(PV1, 2))
            self.condition_dict['PV2'] = float(round(PV2, 2))

            # Set flag to indicate that parameters have been computed
            self.kmeansFlag = 1

    elif self.kmeansFlag == 1 and self.pulsing == 1:
        # State 2: Running Mode
        # --- Pulse Duration Calculations (PT1 and PT2) ---
        # Use only the latest 1000 values of current_data
        latest_1000_current = np.array(current_data[-1000:])

        # Check for threshold crossings in the latest 1000 current_data
        above_thresh_latest = latest_1000_current > self.thresh
        crossings_latest = np.diff(above_thresh_latest.astype(int))

        crossing_found = False

        if np.any(crossings_latest != 0):
            # Find the first crossing
            first_crossing_local_idx = np.where(crossings_latest != 0)[0][0] + 1  # +1 due to diff

            # Calculate global index
            global_index = self.chunks_processed * 1000 + first_crossing_local_idx

            # Determine crossing type
            crossing_value = crossings_latest[first_crossing_local_idx - 1]
            crossing_type = 'rising' if crossing_value == 1 else 'falling'

            # Calculate duration based on last pulse
            if self.last_pulse_type is not None and self.last_pulse_start_index is not None:
                duration_samples = global_index - self.last_pulse_start_index
                duration_seconds = duration_samples * 0.000025  # Adjust as per sampling_interval

                if crossing_type == 'falling' and self.last_pulse_type == 'rising':
                    # High pulse detected
                    self.high_durations.append(duration_seconds)
                    # Limit the list to recent 1000 durations
                    if len(self.high_durations) > 1000:
                        self.high_durations.pop(0)

                    # Update PT1 based on the new high duration
                    PT1 = duration_seconds  # You can refine this calculation as needed
                    self.condition_dict['PT1'] = float(round(PT1, 5))

                elif crossing_type == 'rising' and self.last_pulse_type == 'falling':
                    # Low pulse detected
                    self.low_durations.append(duration_seconds)
                    # Limit the list to recent 1000 durations
                    if len(self.low_durations) > 1000:
                        self.low_durations.pop(0)

                    # Update PT2 based on the new low duration
                    PT2 = duration_seconds  # You can refine this calculation as needed
                    self.condition_dict['PT2'] = float(round(PT2, 5))

            # Update the last pulse info
            self.last_pulse_type = crossing_type
            self.last_pulse_start_index = global_index

            crossing_found = True

        # --- Plateau Detection (PI1, PI2, PV1, PV2) ---
        # Use the full buffer of 4000 current_data and voltage_data
        full_current = np.array(current_data)
        full_voltage = np.array(voltage_data)

        # Create mask where current data is above the threshold
        mask_full = full_current > self.thresh

        # Segment data into high and low pulses
        current_high_segments = separate_regions(full_current, mask_full)
        current_low_segments = separate_regions(full_current, ~mask_full)

        voltage_high_segments = separate_regions(full_voltage, mask_full)
        voltage_low_segments = separate_regions(full_voltage, ~mask_full)

        # Process current_high segments to calculate PI1
        # Compute PI1
        PI1_new = compute_plateau_mean(current_high_segments, blur_filter, eps_current, denoise_length)
        if PI1_new is not None:
            self.condition_dict['PI1'] = float(round(PI1_new, 2))

        # Compute PI2
        PI2_new = compute_plateau_mean(current_low_segments, blur_filter, eps_current, denoise_length)
        if PI2_new is not None:
            self.condition_dict['PI2'] = float(round(PI2_new, 2))

        # Compute PV1
        PV1_new = compute_plateau_mean(voltage_high_segments, blur_filter, eps_voltage, denoise_length)
        if PV1_new is not None:
            self.condition_dict['PV1'] = float(round(PV1_new, 2))

        # Compute PV2
        PV2_new = compute_plateau_mean(voltage_low_segments, blur_filter, eps_voltage, denoise_length)
        if PV2_new is not None:
            self.condition_dict['PV2'] = float(round(PV2_new, 2))


def separate_regions(data_array, mask):
    m0 = np.concatenate(([False], mask, [False]))
    idx = np.flatnonzero(m0[1:] != m0[:-1])
    return [data_array[idx[i]:idx[i+1]] for i in range(0, len(idx), 2)]


def compute_plateau_mean(segments, blur_filter, eps_threshold, denoise_length):
    """
    Computes the mean plateau value from given segments.
    Returns None if no plateau values are found.
    """
    results = []
    for seg in segments:
        if len(seg) > denoise_length:
            # Denoise the segment
            seg_denoised = np.convolve(seg, blur_filter, 'valid')
            seg_second_derivative = np.gradient(np.gradient(seg_denoised))

            # Identify plateau regions
            mask_flat = np.abs(seg_second_derivative) < eps_threshold
            plateau_values = seg_denoised[mask_flat]

            # Only append results if plateau_values were found
            if len(plateau_values) > 0:
                results.append(np.mean(plateau_values))
        # If segment is too short or no plateau found in this segment, do nothing

    # If results are empty, return None to indicate no new plateau value found
    return np.mean(results) if results else None

def in_specification(self):
        in_spec_state = 0
        if self.condition_dict['AON'] == 1:
            in_spec_state = 1
            for key, params in self.specification.items():
                match(key):
                    case 'Low Pulse Voltage':
                        if self.pulsing == 1 and self.kmeansFlag == 1:
                            if params['enabled'] and abs(self.condition_dict["PV2"] - params['value']) > params['precision']:
                                in_spec_state = in_spec_state | 2**1
                        else:
                            in_spec_state = 0  # state of pulsing parameters could not be determined, non-pulsing can still overwrite if out of spec.
                    
                    case 'High Pulse Voltage':
                        if self.pulsing == 1 and self.kmeansFlag == 1:
                            if params['enabled'] and abs(self.condition_dict["PV1"] - params['value']) > params['precision']:
                                in_spec_state = in_spec_state | 2**2
                        else:
                            in_spec_state = 0

                    case 'Low Pulse Current':
                        if self.pulsing == 1 and self.kmeansFlag == 1:
                            if params['enabled'] and abs(self.condition_dict["PI2"] - params['value']) > params['precision']:
                                in_spec_state = in_spec_state | 2**3
                        else:
                            in_spec_state = 0

                    case 'High Pulse Current':
                        if self.pulsing == 1 and self.kmeansFlag == 1:
                            if params['enabled'] and abs(self.condition_dict["PI1"] - params['value']) > params['precision']:
                                in_spec_state = in_spec_state | 2**4
                        else:
                            in_spec_state = 0

                    case 'Low Pulse Time':
                        if self.pulsing == 1 and self.kmeansFlag == 1:
                            if params['enabled'] and abs(self.condition_dict["PT2"] - params['value']) > params['precision']:
                                in_spec_state = in_spec_state | 2**5
                        else:
                            in_spec_state = 0

                    case 'High Pulse Time':
                        if self.pulsing == 1 and self.kmeansFlag == 1:
                            if params['enabled'] and abs(self.condition_dict["PT1"] - params['value']) > params['precision']:
                                in_spec_state = in_spec_state | 2**6
                        else:
                            in_spec_state = 0

                    case 'Voltage':
                        if params['enabled'] and (any(abs(voltage - params['value']) > params['precision'] for voltage in self.meanVoltage[-2:])):
                            in_spec_state = in_spec_state | 2**7 

                    case 'Current':
                        if params['enabled'] and (any(abs(current - params['value']) > params['precision'] for current in self.meanCurrent[-2:])):
                            in_spec_state = in_spec_state | 2**8

                    case 'velocity':
                        if params['enabled'] and abs(self.velocity_list[-1] - params['value']) > params['precision']:
                            in_spec_state = in_spec_state | 2**9
                    
                    case _:
                        print("Unknown specification parameter encountered in 'in_specification' check")
                        in_spec_state = -1

        self.condition_dict['SPC'] = in_spec_state



