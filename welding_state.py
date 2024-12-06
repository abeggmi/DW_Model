# welding_state.py

class WeldingStateMachine:
    def __init__(self):
        self.current_state = 'Preflow'
        # Define stage conditions and associated condition functions
        self.stage_conditions = {
            'Preflow': ['arc_start_attempt', 'turbulencePulse','gas_coverage', 'arc_start_quality'],
            'Arc Start Phase': ['arc_on', 'arc_start_quality', 'arc_start_failure', 'turbulencePulse','gas_coverage', 'arc_stable', 'arc_off', 'acdc', 'polarity'],
            'Welding': ['arc_on', 'arc_stable','arc_voltage', 'arc_start_failure', 'arc_off', 'acdc', 'polarity', 'pulsingV2', 'turbulencePulse','gas_coverage', 'heat_input'],
            # Add other states if needed
        }
        # Additional attributes if needed
        self.state_entry_time = None  # For handling timeouts

    def update_state(self, condition_dict, time_elapsed):
        # Implement state transition logic
        if self.current_state == 'Preflow':
            if condition_dict.get('ASA') == 1:
                self.current_state = 'Arc Start Phase'
                self.state_entry_time = time_elapsed

        elif self.current_state == 'Arc Start Phase':
            if condition_dict.get('AON') == 1:
                self.current_state = 'Welding'
                self.state_entry_time = time_elapsed
            elif condition_dict.get('ASF') == 1:
                # Handle arc failure in Arc Start Phase
                self.current_state = 'Preflow'
                self.state_entry_time = None

        elif self.current_state == 'Welding':
            if condition_dict.get('AON') == 0:
                # Arc is off; transition as needed
                self.current_state = 'Preflow'
                self.state_entry_time = None
            elif condition_dict.get('ASF') == 1:
                # Handle arc failure in Welding
                self.current_state = 'Preflow'
                self.state_entry_time = None


    def get_conditions_to_check(self):
        return self.stage_conditions.get(self.current_state, [])

    def reset(self):
        self.current_state = 'Preflow'
        self.state_entry_time = None
