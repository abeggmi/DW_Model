import numpy as np
import bisect

def turbulence(self):             
    if self.condition_dict['AON'] == 1 and self.meanVoltageAbs[-1] > 4 and self.meanCurrentAbs[-1] > 15 and self.condition_dict['IMO'] == 1 and self.condition_dict['PI1'] == 0 and self.condition_dict['ASA'] == 1: # and self.condition_dict['AUA'] == 0:
        latest_mean = self.meanVoltage[-1]
        latest_range = np.max(self.VoltageDownsaple) - np.min(self.VoltageDownsaple)

        self.MeanArray.append(latest_mean)  # Directly set the rolling mean to the current mean
        self.RangeArray.append(latest_range)
        
        if len(self.MeanArray) < 100:
            RolMean = sum(self.MeanArray) / len(self.MeanArray)  
            RolRange = sum(self.RangeArray) / len(self.RangeArray)  
        else:
            RolMean = sum(self.MeanArray[-100:]) / 100
            RolRange = sum(self.RangeArray[-100:]) / 100
        
        mean_deviation_percentage = (latest_mean/RolMean)-1
        range_deviation_percentage = (latest_range/RolRange)-1            
        
        if mean_deviation_percentage > self.threshold['TAVE'] and 0 < range_deviation_percentage < 1.5:
            self.condition_dict['TUR'] = 1
            if not self.turbulence_times or self.chunks_processed - self.turbulence_times[-1] >= 20:
                self.turbulence_times.append(self.chunks_processed)
        elif mean_deviation_percentage < self.threshold['TAVE'] and range_deviation_percentage < self.threshold['TRAN']:
            self.condition_dict['TUR'] = 0
        #print(self.meanVoltage[-1], self.condition_dict['TUR'], mean_deviation_percentage, range_deviation_percentage)
        

def turbulencePulse(self):   
    # rolling mean, rolling max, rolling min berechnen
    # threshold setzen       self.ASATime = self.chunks_processed   
    if self.condition_dict['AON'] == 1 and self.meanVoltageAbs[-1] > 4 and self.meanCurrentAbs[-1] > 30 and self.chunks_processed - self.ASATime > 250:# and self.condition_dict['AUA'] == 0:
        
        latest_mean = np.mean(self.meanVoltage[-10:])
        latest_range = np.max(self.meanVoltage[-10:])

        self.MeanArray.append(latest_mean)  # Directly set the rolling mean to the current mean
        self.RangeArray.append(latest_range)
        
        if len(self.MeanArray) < 10:
            RolMean = sum(self.MeanArray) / len(self.MeanArray)  
            RolRange = sum(self.RangeArray) / len(self.RangeArray)  
        else:
            RolMean = sum(self.MeanArray[-10:]) / 10
            RolRange = sum(self.RangeArray[-10:]) / 10
        
        mean_deviation_percentage = (latest_mean/RolMean)-1
        range_deviation_percentage = (latest_range/RolRange)-1            
        
        if mean_deviation_percentage > self.threshold['TAVE'] and 0 < range_deviation_percentage < 0.05:
            self.condition_dict['TUR'] = 1
            if not self.turbulence_times or self.chunks_processed - self.turbulence_times[-1] >= 20:
                self.turbulence_times.append(self.chunks_processed)
        elif mean_deviation_percentage < self.threshold['TAVE'] and range_deviation_percentage < self.threshold['TRAN']:
            self.condition_dict['TUR'] = 0
        #print(self.meanVoltage[-1], self.condition_dict['TUR'], mean_deviation_percentage, range_deviation_percentage)

def gas_coverage(self):
    #Using binary search: Checks the first index which is relevant for us if we want to check possible turbulences in the last 400 values. 
    if self.chunks_processed > 400:
        start_index = self.chunks_processed - 400  
        insertion_point = bisect.bisect_left(self.turbulence_times, start_index)

        if len(self.turbulence_times[insertion_point:]) >= 3:
            self.condition_dict['GCI'] = 1
            return True
        else:
            self.condition_dict['GCI'] = 0
            return False

def gas_flow_rate(self):
    if self.condition_dict['AON'] == 1 and sum(self.ArcAttemptTrack) > 200 and self.meanCurrentAbs[-1] > 15 and self.condition_dict['TUR'] == 0 and (self.chunks_processed - self.ASATime) > 60 and len(self.MeanArray) > 2: 
        if len(self.MeanArray) < 50:
            RolMean = sum(self.MeanArray[:-1]) / (len(self.MeanArray) - 1)
        else:
            RolMean = sum(self.MeanArray[-51:-1]) / 50                     
                
        shift = np.abs(self.meanVoltage[-1] - RolMean)
                    
        if len(self.VoltageStd) >= 50:
            rolling_std = sum(self.VoltageStd[-51:-1]) / 50  
        elif len(self.VoltageStd) < 50:
            rolling_std = sum(self.VoltageStd[:-1]) / (len(self.VoltageStd)-1)
        
        if rolling_std < 0.045 and shift < 0.2 and rolling_std is not None:
            self.GasFlowCriteria.append(1)
        elif 0.045 <= rolling_std <= 0.055 and shift < 0.2 and rolling_std is not None:
            self.GasFlowCriteria.append(2)
        elif 0.055 <= rolling_std and shift < 0.2 and rolling_std is not None:
            self.GasFlowCriteria.append(3)
        
        if len(self.GasFlowCriteria) >= 20:
            last_ten = self.GasFlowCriteria[-20:]
            if all(x == last_ten[0] for x in last_ten):
                    self.condition_dict['GFR'] = last_ten[0]
