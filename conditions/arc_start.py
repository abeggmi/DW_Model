import numpy as np

def arc_start_attempt(self, voltage_buffer, chunks_processed):
    if self.condition_dict['ASA'] == 0 and self.condition_dict['AON'] == 0:
        condHF = ((voltage_buffer >= 85)) | ((voltage_buffer <= -85))
        condTS = ((voltage_buffer >= 35) & (voltage_buffer <= 80)) | ((voltage_buffer <= -35) & (voltage_buffer >= -80))
        sequence_length = 3
        conv_HS = np.convolve(condHF, np.ones(sequence_length, dtype=int), 'valid')
        conv_TS = np.convolve(condTS, np.ones(sequence_length, dtype=int), 'valid')
        # Check if there is a desired sequence
        isHF = np.any(conv_HS == sequence_length)
        isTS = np.any(conv_TS == sequence_length)
        if isHF:
            self.ASA_Criteria.append(2)
            if self.ASATime == 0:
                self.ASATime = chunks_processed
        elif isTS:
            self.ASA_Criteria.append(1)
            if self.ASATime == 0:
                self.ASATime = chunks_processed
        else:
            self.ASA_Criteria.append(0)
        # Set flags for condition_dict
        if 2 in self.ASA_Criteria[-3:] and self.condition_dict['AON'] == 0 and self.condition_dict['ASA'] == 0:
            self.condition_dict['ASA'] = 1
            self.condition_dict['ASM'] = 1
        elif 1 in self.ASA_Criteria[-3:] and (chunks_processed - self.ASATime >= 2) and self.condition_dict['AON'] == 0 and self.condition_dict['ASA'] == 0:
            self.condition_dict['ASA'] = 1
            self.condition_dict['ASM'] = 2


def arc_on(self):
    self.ArcOnCriteria.append(3 < self.meanVoltageAbs[-1] < 35)   
    if np.all(self.ArcOnCriteria[-10:]) and self.condition_dict['ASA'] == 1 and self.condition_dict['AON'] == 0 and sum(self.ArcAttemptTrack) >= 10:
        self.condition_dict['AON'] = 1
        self.condition_dict['ASF'] = 0



def arc_start_quality(self, voltage_data):
    voltage_data = np.array(voltage_data)
    if self.state == "listening_ignition":
        if np.any(voltage_data > 85):
            self.ind_asq = (self.chunks_processed-1) * len(voltage_data) + np.where(voltage_data > 85)[0][0]
            self.state = "listening_descendingFlank"
            arc_start_quality(self, voltage_data)
            return
    
    if self.state == "listening_descendingFlank": 
        below_35_indices = np.where(voltage_data < 35)[0]
        if below_35_indices.size > 0:
            valid_indices = (self.chunks_processed-1) * len(voltage_data) + below_35_indices
            valid_indices = valid_indices[valid_indices > self.ind_asq]
            if len(valid_indices) > 0:                    
                first_below_35_index = valid_indices[0]
                absolute_index = first_below_35_index
                self.voltage_below_35_time = absolute_index
                self.state = "collecting_data"
                self.voltage_data_accumulated = voltage_data[first_below_35_index:]
                start_index = first_below_35_index - (self.chunks_processed-1) * len(voltage_data)
                self.voltage_data_accumulated = voltage_data[start_index:]

    elif self.state == "collecting_data":
        if self.voltage_data_accumulated.size < self.samples_needed_for_roc:
            self.voltage_data_accumulated = np.append(self.voltage_data_accumulated, voltage_data)
        
        if self.voltage_data_accumulated.size >= self.samples_needed_for_roc:
            # Calculate RoC for the accumulated data
            roc_values = np.abs(np.diff(self.voltage_data_accumulated[:self.samples_needed_for_roc]))
            mean_roc = roc_values.mean()
            self.condition_dict['ASQ'] = np.around(mean_roc, decimals=4)
            self.rate_of_change_calculated = True


def arc_start_failure(self):
    if self.condition_dict['ASM'] == 1:
        if sum(self.ArcAttemptTrack) == 120 and not self.condition_dict['AON']:    # HF (120 = 3 seconds)
            self.condition_dict['ASF'] = 1
            self.condition_dict['ASA'] = 0
            self.condition_dict['ASM'] = 0
            self.condition_dict['AON'] = 0
            self.condition_dict['ASQ'] = 0 
            return True  
    elif self.condition_dict['ASM'] == 2:
        if sum(self.ArcAttemptTrack) == 400 and not self.condition_dict['AON']:
            self.condition_dict['ASF'] = 1
            self.condition_dict['ASA'] = 0
            self.condition_dict['ASM'] = 0
            self.condition_dict['AON'] = 0
            self.condition_dict['ASQ'] = 0 
            return True             
    return False   