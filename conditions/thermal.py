
import numpy as np

def heat_input(self):
    eta = 0.7
    valid_velocity = next((v for v in reversed(self.position_tracker.velocity_list) if not np.isnan(v)), np.nan)

    if np.isnan(valid_velocity):        
        return 0 

    if valid_velocity > 1e-6:  # Avoid division by zero
        heat_input = eta*(self._mean_voltage[-1] * self._mean_current[-1]) / valid_velocity
        self.heat_input_list.append(heat_input)
    else:
        self.heat_input_list.append(0) # If velocity is invalid , set heat input to 0
    #print(self.heat_input_list[-1], self._mean_voltage[-1], self._mean_current[-1], valid_velocity)
