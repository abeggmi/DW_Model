import numpy as np
import bisect

def turbulence(self):
    if self.condition_dict['AON'] == 1 and self.pulsing == 0 and self._mean_voltage_abs[-1] > 4 and self._mean_current_abs[-1] > 15 and self.condition_dict['IMO'] == 1 and self.condition_dict['PI1'] == 0 and self.condition_dict['ASM'] == 1: # and self.condition_dict['AUA'] == 0:
        latest_mean = self._mean_voltage[-1]
        latest_range = np.max(self._voltage_downsample) - np.min(self._voltage_downsample)

        self._mean_array.append(latest_mean)  # Directly set the rolling mean to the current mean
        self._range_array.append(latest_range)
        
        RolMean = sum(self._mean_array) / len(self._mean_array)  
        RolRange = sum(self._range_array) / len(self._range_array)
        
        mean_deviation_percentage = (latest_mean/RolMean)-1
        range_deviation_percentage = (latest_range/RolRange)-1            
        
        if mean_deviation_percentage > self.threshold['TAVE'] and 0 < range_deviation_percentage < 1.5:
            self.condition_dict['TUR'] = 1
            if not self._turbulence_times or self.chunks_processed - self._turbulence_times[-1] >= 20:
                self._turbulence_times.append(self.chunks_processed)
        elif mean_deviation_percentage < self.threshold['TAVE'] and range_deviation_percentage < self.threshold['TRAN']:
            self.condition_dict['TUR'] = 0
        #print(self._mean_voltage[-1], self.condition_dict['TUR'], mean_deviation_percentage, range_deviation_percentage)
        

def turbulencePulse(self):   
    # rolling mean, rolling max, rolling min berechnen
    # threshold setzen       self.ASATime = self.chunks_processed   
    if self.condition_dict['AON'] == 1 and self._mean_voltage_abs[-1] > 4 and self._mean_current_abs[-1] > 30 and self.chunks_processed - self.ASATime > 250:# and self.condition_dict['AUA'] == 0:
        
        latest_mean = np.mean(self._mean_voltage[-10:])
        latest_range = np.max(self._mean_voltage[-10:])

        self._mean_array.append(latest_mean)  # Directly set the rolling mean to the current mean
        self._range_array.append(latest_range)
        
        RolMean = sum(self._mean_array) / len(self._mean_array)  
        RolRange = sum(self._range_array) / len(self._range_array)
        
        mean_deviation_percentage = (latest_mean/RolMean)-1
        range_deviation_percentage = (latest_range/RolRange)-1            
        
        if mean_deviation_percentage > self.threshold['TAVE'] and 0 < range_deviation_percentage < 0.05:
            self.condition_dict['TUR'] = 1
            if not self._turbulence_times or self.chunks_processed - self._turbulence_times[-1] >= 20:
                self._turbulence_times.append(self.chunks_processed)
        elif mean_deviation_percentage < self.threshold['TAVE'] and range_deviation_percentage < self.threshold['TRAN']:
            self.condition_dict['TUR'] = 0
        #print(self._mean_voltage[-1], self.condition_dict['TUR'], mean_deviation_percentage, range_deviation_percentage)

def gas_coverage(self):
    #Using binary search: Checks the first index which is relevant for us if we want to check possible turbulences in the last 400 values. 
    if self.chunks_processed > 400:
        start_index = self.chunks_processed - 400  
        insertion_point = bisect.bisect_left(self._turbulence_times, start_index)

        if insertion_point > len(self._turbulence_times) - 3:  # if more than 2 turbulences in last 400 chunks
            self.condition_dict['GCI'] = 1
            return True
        else:
            self.condition_dict['GCI'] = 0
            return False

def gas_flow_rate(self):
    if self.condition_dict['AON'] == 1 and self._arc_attempt_track > 200 and self._mean_current_abs[-1] > 15 and self.condition_dict['TUR'] == 0 and (self.chunks_processed - self.ASATime) > 60 and len(self._mean_array) > 2: 
        RolMean = np.mean(self._mean_array)  # TODO: check if this should be returned to mean of self._mean_array[-51:]
                
        shift = np.abs(self._mean_voltage[-1] - RolMean)

        rolling_std = np.mean(self._voltage_std)
        
        if rolling_std < 0.045 and shift < 0.2 and rolling_std is not None:
            self._gas_flow_criteria.append(1)
        elif 0.045 <= rolling_std <= 0.055 and shift < 0.2 and rolling_std is not None:
            self._gas_flow_criteria.append(2)
        elif 0.055 <= rolling_std and shift < 0.2 and rolling_std is not None:
            self._gas_flow_criteria.append(3)
        
        if len(self._gas_flow_criteria) >= 20:
            if all(x == self._gas_flow_criteria[0] for x in self._gas_flow_criteria):
                    self.condition_dict['GFR'] = self._gas_flow_criteria[0]
