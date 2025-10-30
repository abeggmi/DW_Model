

"""
   
    def pulsing(self, voltage_data, current_data, condition_dict):        
        pulsing = 1 if np.max(self._mean_current_abs[-10:]) - np.min(self._mean_current_abs[-10:]) > 5 and self.condition_dict['IMO'] == 1 else 0

        if self.condition_dict['AON'] == 1 and (self.chunks_processed - self.ASATime) < 600 and self.condition_dict['PT1'] == 0 and pulsing == 1:
            self.CurrentMeanArray.append(self._mean_current[-1])
            
            if len(self.CurrentMeanArray) > 120:
                current_mean_deque = deque(self.CurrentMeanArray, maxlen=120)
                CurrentRolMean = sum(current_mean_deque) / 120
                
                # Efficient zero-crossing detection
                condition_upwards = (current_data[:-1] <= CurrentRolMean) & (current_data[1:] > CurrentRolMean)
                condition_downwards = (current_data[:-1] > CurrentRolMean) & (current_data[1:] <= CurrentRolMean)
                crossing_upwards = (np.where(condition_upwards)[0] + 1)+self.chunks_processed * 1000
                crossing_downwards = (np.where(condition_downwards)[0] + 1)+self.chunks_processed * 1000
                if crossing_upwards.size > 0:
                    self.PulsCrossingUpwards.extend(crossing_upwards)
                # Extend PulsCrossingDownwards only if crossing_downwards is not empty
                if crossing_downwards.size > 0:
                    self.PulsCrossingDownwards.extend(crossing_downwards) 
                
                crossings = np.where(condition_upwards | condition_downwards)[0] + 1
                crossings += self.chunks_processed * 1000
                
                if crossings.size > 0:
                    self.PulsingZeroCrossing.extend(crossings)
                
                if len(self.PulsingZeroCrossing) > 5:
                    crossing_intervals = np.diff(self.PulsingZeroCrossing)
                    t1_times = crossing_intervals[1::2]
                    t2_times = crossing_intervals[0::2]
                    self.condition_dict['PT1'] = round((np.mean(t1_times) if t1_times.size > 0 else 0) * 0.000025, 5)
                    self.condition_dict['PT2'] = round((np.mean(t2_times) if t2_times.size > 0 else 0) * 0.000025, 5)
            
            # Condition for updating histograms and current buffer
            if self.condition_dict['PI1'] == 0:
                if len(self._puls_current_buffer) < 100000:
                    self._puls_current_buffer.extend(current_data)
                else:
                    hist, bin_edges = np.histogram(self._puls_current_buffer, bins=5000, density=True)
                    bin_centers = (bin_edges[:-1] + bin_edges[1:]) / 2
                    I1_index = np.argmax(hist)
                    I1 = round(bin_centers[I1_index], 2)
                    hist[I1_index] = 0  # zero out the peak to find the second peak
                    I2_index = np.argmax(hist)
                    I2 = round(bin_centers[I2_index], 2)
                    if abs(I2 - I1) > 1:
                        self.condition_dict['PI1'] = I1
                        self.condition_dict['PI2'] = I2
                        
        
        if self.condition_dict['AON'] == 1 and self.condition_dict['PT1'] != 0 and (self.chunks_processed - self.ASATime) > 401:
            if not self.hasProcessedVoltages:
                for i in range(len(self.PulsCrossingUpwards)):
                    index = self.PulsCrossingUpwards[i]
                    chunk_index = int((index // 1000) - 1)
                    OvershootMaxV = np.max([self.maxVoltageValue[chunk_index], self.maxVoltageValue[chunk_index+1]])
                    lower_index = int(self.PulsCrossingDownwards[-2] + (7/8)*(self.PulsCrossingUpwards[-1] - self.PulsCrossingDownwards[-2]))
                    LowerPlateauV = self.minVoltageValue[int(lower_index // 1000)]
                    # print(int(self.PulsCrossingDownwards[-2])*0.000025)
                    self.PulsOvershootMax.append(OvershootMaxV)          
                    self.PulsUndershootMax.append(LowerPlateauV)
                for i in range(len(self.PulsCrossingDownwards)):
                    index = self.PulsCrossingDownwards[i]
                    chunk_index = int((index // 1000) - 1)
                    UndershootMinV = np.min([self.minVoltageValue[chunk_index], self.minVoltageValue[chunk_index+1], self.minVoltageValue[chunk_index+2]])
                    higher_index = int(self.PulsCrossingUpwards[-1] + (7/8)*(self.PulsCrossingDownwards[-1] - self.PulsCrossingUpwards[-1]))
                    HigherPlateauV = self.maxVoltageValue[int(higher_index // 1000)]
                    # print(int(self.PulsCrossingUpwards[-2])*0.000025)
                    self.PulsUndershootMin.append(UndershootMinV) 
                    self.PulsOvershootMin.append(HigherPlateauV) 
                self.condition_dict['PV1'] = round(((np.mean(self.PulsOvershootMax)-np.mean(self.PulsOvershootMin))/np.mean(self.PulsOvershootMin))*100,2)
                self.condition_dict['PV2'] = round(((np.mean(self.PulsUndershootMax)-np.mean(self.PulsUndershootMin))/np.mean(self.PulsUndershootMax))*100,2)
                self.hasProcessedVoltages = True  # Set the flag to True after processing



    def pulsingV3(self, voltage_data, current_data, condition_dict):
            pulsing = 1 if np.max(self._mean_current_abs[-10:]) - np.min(self._mean_current_abs[-10:]) > 5 and condition_dict['IMO'] == 1 else 0

            if condition_dict['AON'] == 1 and (self.chunks_processed - self.ASATime) > 300 and self.kmeansFlag == 0 and pulsing == 1:
                self.CurrentMeanArray.append(self._mean_current[-1])
                # Collect data until _puls_current_buffer and _puls_voltage_buffer reach the desired size
                if len(self._puls_current_buffer) < 100000:
                    self._puls_current_buffer.extend(current_data)
                    self._puls_voltage_buffer.extend(voltage_data)
                
                # Perform K-means clustering once buffer has enough data
                if len(self._puls_current_buffer) >= 100000:
                    
                    # Combine current and voltage data into a 2D array for simultaneous K-means clustering
                    combined_data = np.column_stack((self._puls_current_buffer[-100000:], self._puls_voltage_buffer[-100000:]))
                    kmeans = KMeans(n_clusters=2, random_state=0).fit(combined_data)
                    centers = kmeans.cluster_centers_
                    labels = kmeans.labels_
                    
                    # Determine which center is upper plateau and which is lower, based on current values
                    if centers[0, 0] > centers[1, 0]:  # Comparing the current component
                        upper_cluster, lower_cluster = 0, 1
                    else:
                        upper_cluster, lower_cluster = 1, 0
                    
                    # Calculate t1 and t2 values based on cluster transitions
                    transitions = np.where(np.diff(labels) != 0)[0] + 1
                    t1_values, t2_values = [], []

                    for i in range(len(transitions) - 1):
                        period_labels = labels[transitions[i]:transitions[i + 1]]
                        if i % 2 == 0:  # Even index -> t1 interval (upper plateau)
                            t1 = np.sum(period_labels == upper_cluster) * 0.000025
                            t1_values.append(t1)
                        else:  # Odd index -> t2 interval (lower plateau)
                            t2 = np.sum(period_labels == lower_cluster) * 0.000025
                            t2_values.append(t2)

                    
                    # Set PI1, PI2, PV1, and PV2 from combined centers
                    self.condition_dict['PI1'] = float(round(centers[upper_cluster, 0], 2))  # Current plateau
                    self.condition_dict['PI2'] = float(round(centers[lower_cluster, 0], 2))
                    self.condition_dict['PV1'] = float(round(centers[upper_cluster, 1], 2))  # Voltage plateau
                    self.condition_dict['PV2'] = float(round(centers[lower_cluster, 1], 2))
                    self.condition_dict['PT1'] = float(round(np.mean(t1_values), 5) if t1_values else 0)
                    self.condition_dict['PT2'] = float(round(np.mean(t2_values), 5) if t2_values else 0)
                    self.kmeansFlag = 1
"""
