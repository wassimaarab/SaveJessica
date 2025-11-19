"""
Strategy template for the Morty Express Challenge.

This file provides a template for implementing your own strategy
to maximize the number of Morties saved.

The challenge: The survival probability of each planet changes over time
(based on the number of trips taken). Your strategy should adapt to these
changing conditions.
"""

from abc import ABC, abstractmethod
from api_client import SphinxAPIClient
from data_collector import DataCollector
import pandas as pd
import numpy as np
from scipy.optimize import minimize
from strategy import MortyRescueStrategy

class myMortyStrategy(MortyRescueStrategy):
    """
    ADAPTIVE STRATEGY WITH PERIODIC KALMAN FILTERING
    
    Planet survival distributions:
    - Planet 0: ((1+sin(2*pi*x/10 +ct0))/2)   [Period: 10 steps]
    - Planet 1: ((1+sin(2*pi*x/20+ct1))/2)    [Period: 20 steps]
    - Planet 2: ((1+sin(2*pi*x/200+ct2))/2)   [Period: 200 steps]
    
    1. Update phase constant estimate using Kalman filter:This allows real-time adaptation as new data arrives.
    2. Multi-planet exploration strategy during uncertainty (UCB)
    3. Dynamic confidence thresholds
    4. Smarter batch sending with risk assessment
    5. Strike recovery protocol
    """
    
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.periods = {0: 10, 1: 20, 2: 200}
        
    def initialize_kalman_state(self):
        return {
            'ct_estimate': 0.0,        
            'ct_variance': 4.0,         
            'process_noise': 0.01,      
            'measurement_noise': 0.1   
        }
    
    def kalman_update(self, kalman_state, planet_id, step, observed_survival_rate):   
        period = self.periods[planet_id]
        ct = kalman_state['ct_estimate']
        P = kalman_state['ct_variance']
        Q = kalman_state['process_noise']
        R = kalman_state['measurement_noise']
        
        ct_pred = ct
        P_pred = P + Q
        
        predicted_rate = (1 + np.sin(2*np.pi * step / period + ct_pred)) / 2
        innovation = observed_survival_rate - predicted_rate
        
        gradient = np.cos(2*np.pi * step / period + ct_pred) * np.pi / period
        S = gradient**2 * P_pred + R
        K = P_pred * gradient / S
        
        kalman_state['ct_estimate'] = ct_pred + K * innovation
        kalman_state['ct_variance'] = (1 - K * gradient) * P_pred
        
        return kalman_state
    
    def fit_initial_parameters(self, planet_id, history):
        """
        Initial parameter fitting with outlier rejection.
        Uses weighted least squares to handle noisy early data.
        """
        if len(history) < 5:
            return 0, 10.0  
        
        period = self.periods[planet_id]
        
        steps = np.array([h[0] for h in history])
        survival_rates = np.array([h[1]/h[2] if h[2] > 0 else 0 for h in history])
        sample_sizes = np.array([h[2] for h in history])
        
        weights = np.sqrt(sample_sizes)
        
        def model(x, ct):
            return (1 + np.sin(2*np.pi * x / period + ct)) / 2
        
        def weighted_loss(ct):
            predicted = model(steps, ct[0])
            residuals = predicted - survival_rates
            return np.sum(weights * residuals**2)
        
        # Try multiple starting points to avoid local minima
        best_ct = 0
        best_loss = float('inf')
        
        for start_ct in np.linspace(-np.pi, np.pi, 5):
            result = minimize(weighted_loss, x0=[start_ct], 
                            bounds=[(-2*np.pi, 2*np.pi)], method='L-BFGS-B')
            if result.fun < best_loss:
                best_loss = result.fun
                best_ct = result.x[0]
        
        # Estimate uncertainty from residuals
        predicted = model(steps, best_ct)
        mse = np.mean((predicted - survival_rates)**2)
        uncertainty = max(mse, 0.01)
        
        return best_ct, uncertainty
    
    def predict_with_confidence(self, planet_id, step, kalman_state):
        period = self.periods[planet_id]
        ct = kalman_state['ct_estimate']
        ct_var = kalman_state['ct_variance']
        
        mean_prob = (1 + np.sin(2*np.pi * step / period + ct)) / 2

        gradient = np.cos(2*np.pi * step / period + ct) * 0.5
        prob_variance = (gradient**2) * ct_var
        prob_std = np.sqrt(prob_variance)
        
        return mean_prob, prob_std
    
    def calculate_expected_value(self, prob_mean, prob_std, morties_to_send):
        # Use 1-sigma lower bound for conservative estimate
        conservative_prob = max(0, prob_mean - prob_std)
        expected_saved = morties_to_send * conservative_prob
        expected_lost = morties_to_send * (1 - conservative_prob)
        
        return expected_saved - 0.5 * expected_lost 
    
    def explore_during_strike(self, planet_history, kalman_states, current_step):
        exploration_results = {}
        
        for planet_id in [0, 1, 2]:
            prob_mean, prob_std = self.predict_with_confidence(planet_id, current_step, kalman_states[planet_id])
            
            # Upper confidence bound
            ucb = prob_mean + 1.5 * prob_std
            
            exploration_results[planet_id] = {
                'mean': prob_mean,
                'std': prob_std,
                'ucb': ucb,
                'data_points': len(planet_history[planet_id])
            }
        
        best_planet = max(exploration_results, key=lambda p: exploration_results[p]['ucb']) # Choose planet with highest UCB 

        
        return best_planet, exploration_results
    
    def execute_strategy(self, exploration_morties: int = 50):
 
        print("\n===  ADAPTIVE STRATEGY WITH KALMAN FILTERING ===")
        
        status = self.client.get_status()
        morties_remaining = status['morties_in_citadel']
        
        print(f"Starting with {morties_remaining} Morties")
        
        # Initialize tracking
        planet_history = {0: [], 1: [], 2: []}
        kalman_states = {
            0: self.initialize_kalman_state(),
            1: self.initialize_kalman_state(),
            2: self.initialize_kalman_state()
        }
        
        print(f"\n=== PHASE 1: INITIAL EXPLORATION ({exploration_morties} morties) ===")
        
        morties_per_planet = exploration_morties // 3
        for planet_id in [0, 1, 2]:
            print(f"Exploring Planet {planet_id}...")
            for i in range(morties_per_planet):
                if morties_remaining > 0:
                    result = self.client.send_morties(planet_id, 1)
                    survived = result['survived']
                    current_step = result['steps_taken']
                    
                    planet_history[planet_id].append((current_step, survived, 1))
                    
                    kalman_states[planet_id] = self.kalman_update(
                        kalman_states[planet_id], planet_id, 
                        current_step, float(survived)
                    )
                    
                    morties_remaining = result['morties_in_citadel']
                    
                    if (i + 1) % 5 == 0:
                        ct = kalman_states[planet_id]['ct_estimate']
                        var = kalman_states[planet_id]['ct_variance']
                        print(f"  After {i+1} trips: ct={ct:.3f}, uncertainty={var:.3f}")
        
        print("\n=== INITIAL PARAMETER FITTING ===")
        for planet_id in [0, 1, 2]:
            ct, uncertainty = self.fit_initial_parameters(planet_id, planet_history[planet_id])
            kalman_states[planet_id]['ct_estimate'] = ct
            kalman_states[planet_id]['ct_variance'] = uncertainty
            print(f"  Planet {planet_id}: ct={ct:.4f}, uncertainty={uncertainty:.4f}")
        
        print("\n=== PHASE 2: ADAPTIVE EXPLOITATION ===")
        
        total_trips = 0
        consecutive_losses = 0
        batch_size = 1
        
        while morties_remaining > 0:
            status = self.client.get_status()
            current_step = status['steps_taken']
            
            if consecutive_losses >= 3:
                print(f"\n STRIKE DETECTED ({consecutive_losses} losses) - Exploring...")
                best_planet, exploration_info = self.explore_during_strike(
                    planet_history, kalman_states, current_step
                )
                batch_size = 1  
                
                for pid, info in exploration_info.items():
                    print(f"  P{pid}: mean={info['mean']:.3f}, std={info['std']:.3f}, ucb={info['ucb']:.3f}")
            else:
                expected_values = {}
                
                for planet_id in [0, 1, 2]:
                    prob_mean, prob_std = self.predict_with_confidence(
                        planet_id, current_step, kalman_states[planet_id]
                    )
                    ev = self.calculate_expected_value(prob_mean, prob_std, batch_size)
                    expected_values[planet_id] = (ev, prob_mean, prob_std)
                
                best_planet = max(expected_values, key=lambda p: expected_values[p][0])
                prob_mean, prob_std = expected_values[best_planet][1], expected_values[best_planet][2]
            
            prob_mean, prob_std = self.predict_with_confidence(
                best_planet, current_step, kalman_states[best_planet]
            )
            
            # Choose batch size base on confidence and the probability 
            if prob_std < 0.05:  # High confidence
                if prob_mean > 0.98:
                    batch_size = min(3, morties_remaining)
                elif prob_mean > 0.90:
                    batch_size = min(2, morties_remaining)
                else:
                    batch_size = 1
            else:  # Low confidence 
                batch_size = 1
            
            if total_trips % 10 == 0:
                print(f"\nStep {current_step}: Planet {best_planet} | "
                      f"Prob: {prob_mean:.3f}±{prob_std:.3f} | Sending: {batch_size}")
                for pid in [0, 1, 2]:
                    pm, ps = self.predict_with_confidence(pid, current_step, kalman_states[pid])
                    print(f"  P{pid}: {pm:.3f}±{ps:.3f}")
            
            # Send morties
            morties_to_send = min(batch_size, morties_remaining)
            result = self.client.send_morties(best_planet, morties_to_send)
            
            survived = result['survived']
            morties_remaining = result['morties_in_citadel']
            current_step = result['steps_taken']
            
            # Update history
            planet_history[best_planet].append((current_step, survived, morties_to_send))
            
            # Update Kalman filter
            survival_rate = survived / morties_to_send
            kalman_states[best_planet] = self.kalman_update(
                kalman_states[best_planet], best_planet, 
                current_step, survival_rate
            )
            
            # Track consecutive losses
            if survived < morties_to_send:
                consecutive_losses += 1
                batch_size = 1 
                print(f" Loss! (consecutive: {consecutive_losses})")
            else:
                consecutive_losses = 0
                print(f" All survived!")
            
            total_trips += 1
            last_planet = best_planet
            
            # Refit every 200 trips
            if total_trips % 200 == 0:
                print(f"\n PERIODIC REFIT at trip {total_trips}")
                for planet_id in [0, 1, 2]:
                    if len(planet_history[planet_id]) >= 20:
                        ct, uncertainty = self.fit_initial_parameters(
                            planet_id, planet_history[planet_id]
                        )
                        kalman_states[planet_id]['ct_estimate'] = ct
                        kalman_states[planet_id]['ct_variance'] = uncertainty
                        print(f"  P{planet_id}: ct={ct:.4f}, unc={uncertainty:.4f}")
            
            # Progress report
            if total_trips % 50 == 0:
                saved = result['morties_on_planet_jessica']
                lost = result['morties_lost']
                print(f" Progress: {saved} saved | {lost} lost | {morties_remaining} remaining")
        
        final_status = self.client.get_status()
        print("\n" + "="*60)
        print("FINAL RESULTS")
        print("="*60)
        print(f"✓ Morties Saved: {final_status['morties_on_planet_jessica']}")
        print(f"✗ Morties Lost: {final_status['morties_lost']}")
        print(f"📈 Success Rate: {(final_status['morties_on_planet_jessica']/1000)*100:.2f}%")
        print(f"🎯 Total Steps: {final_status['steps_taken']}")
        
        print("\n=== FINAL KALMAN ESTIMATES ===")
        for planet_id in [0, 1, 2]:
            ct = kalman_states[planet_id]['ct_estimate']
            var = kalman_states[planet_id]['ct_variance']
            print(f"  Planet {planet_id}: ct={ct:.4f}, variance={var:.4f}")
        
        return final_status

    
def run_strategy(strategy_class, exploration_morties: int = 60):
    """
    Initialize client & strategy, start episode and run the strategy.
    """
    client = SphinxAPIClient()
    strategy = strategy_class(client)

    print("Starting new episode...")
    client.start_episode()

    # Execute strategy (includes exploration internally)
    final = strategy.execute_strategy(exploration_morties)
    return final


if __name__ == "__main__":
    print("Morty Express Challenge - Strategy Module")
    print("="*60)
    
    print("\nAvailable strategies:")
    print("1. SimpleGreedyStrategy - Pick best planet and stick with it")
    print("2. AdaptiveStrategy - Monitor and adapt to changing conditions")
    
    print("\nExample usage:")
    print("  run_strategy(SimpleGreedyStrategy, explore_trips=30)")
    print("  run_strategy(AdaptiveStrategy, explore_trips=30)")
    
    print("\nTo create your own strategy:")
    print("1. Subclass MortyRescueStrategy")
    print("2. Implement the execute_strategy() method")
    print("3. Use self.client to interact with the API")
    print("4. Use self.collector to analyze data")
    
    # Uncomment to run:
    run_strategy(myMortyStrategy)
