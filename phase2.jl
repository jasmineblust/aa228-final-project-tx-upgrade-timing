# Final Project: Phase 2 (unknown completion rate)
# Bayes-adaptive MDP: Beta belief over completion rate θ, solved exactly by backward induction

######## Phase 1 Parameters ##########
const BLOCK_MW = 100  # one load block = 100 MW
const P0 = 10  # initial interconnection queue (data centers waiting to interconnect): 10 blocks (1,000 MW)
const CAP0 = 2  # initial spare transmission capacity: 2 blocks (200 MW)
const UPG = 5  # transmission upgrade adds 5 blocks (500 MW)
const L = 6  # transmission upgrade lead time in years
const COST = 800.0  # upgrade cost, $M (500 MW x $1.6M/MW)
# const PENALTY = 50.0  # $M per block-year of unserved load (placeholder)
# PENALTY is now passed in as an argument ($M per 100 MW block-year; 50 = $0.5M/MW-year)
const P_ENERGIZE = 0.10  # yearly probability that a queued block becomes ready to interconnect
const Q_WITHDRAW = 0.20  # yearly probability that a queued block withdraws
const T = 15  # planning horizon (years)
const γ = 0.95  # discount factor

###### Define the State Space ######
# P = blocks still pending in the queue
# E = blocks ready to interconnect (data center built and requesting power)
# u = upgrade status where -1 means not started, 0 means complete, and 1 to L is number of years until complete
states = [(P, E, u) for P in 0:P0 for E in 0:P0 for u in -1:L if P + E <= P0]
# println(length(states))
# P + E <= P0 because no new arrival to queue (an uncertainty that has not been introduced)

##### Helper Functions ######
capacity(u) = CAP0 + (u == 0 ? UPG : 0)  # extra capacity only once the upgrade is complete
unserved(E, u) = max(E - capacity(u), 0)  # number of blocks ready to connect beyond available transmission capacity

###### Interconnection Queue Transitions ######
# Returns a list of (P_next, E_next, probability)
function queue_transitions(P, E)
    outcomes = Tuple{Int,Int,Float64}[]
    r = 1 - P_ENERGIZE - Q_WITHDRAW  # probability that a block stays pending
    for k in 0:P  # k blocks become ready to connect
        for w in 0:(P - k)  # w blocks withdraw
            prob = binomial(P, k) * binomial(P - k, w) * P_ENERGIZE^k * Q_WITHDRAW^w * r^(P - k - w)
            push!(outcomes, (P - k - w, E + k, prob))
        end
    end
    return outcomes
end

######## Phase 2: unknown completion rate with Beta belief ########
const ρ_RESOLVE = P_ENERGIZE + Q_WITHDRAW  # 0.3: yearly prob. a pending block resolves (i.e. either energizes or withdraws, no longer pending) (assumed known)
const α0 = 1.0  # prior pseudocount for "ready to energize"
const β0 = 2.0  # prior pseudocount for "withdraw" (prior mean = 1/3, matching CEC's 33% used in Phase 1)

# Probability that k of n resolving blocks become ready to energize, given a Beta(α, β) belief
function beta_binomial(k, n, α, β) # Generalizes Eqn 15.1 from textbook to several blocks resolving at once
    num = 1.0  # numerator
    for i in 0:(k - 1)
        num *= (α + i)
    end
    for j in 0:(n - k - 1)
        num *= (β + j)
    end
    den = 1.0  # denominator
    for m in 0:(n - 1)
        den *= (α + β + m)
    end
    return binomial(n, k) * num / den
end

# Returns a list of (P_next, E_next, probability) using the planner's current belief
function queue_transitions_bayes(P, E)
    W = P0 - P - E  # blocks withdrawn so far
    α = α0 + E    # posterior pseudocounts (prior pseudocount + ready to energize count)
    β = β0 + W    # posterior pseudocounts (prior pseudocount + withdrawn count)
    outcomes = Tuple{Int,Int,Float64}[]
    for n in 0:P  # n blocks resolve this year
        p_n = binomial(P, n) * ρ_RESOLVE^n * (1 - ρ_RESOLVE)^(P - n)  # probability that exactly n of the P pending blocks resolve this year
        for k in 0:n  # k of them become ready to energize; n - k withdrawn
            prob = p_n * beta_binomial(k, n, α, β)
            push!(outcomes, (P - n, E + k, prob))
        end
    end
    return outcomes
end

###### Action Space ######
# Can only start the upgrade if it hasn't been started yet
actions(s) = s[3] == -1 ? [:wait, :build] : [:wait]

###### Upgrade Status Transition ######
function next_u(u, a)
    if u == -1  # upgrade not started
        return a == :build ? L - 1 : -1
    elseif u > 0  # upgrade under construction: count down one year
        return u - 1
    else  # already complete
        return 0
    end
end

####### Reward ($M) #######
function reward(s, a, penalty)
    P, E, u = s
    r = -penalty * unserved(E, u)  # cost of load that is ready but can't connect this year
    if a == :build
        r -= COST  # one-time upgrade cost, paid when started
    end
    return r
end

##### Value Iteration using Bellman Backup #####
# Finite horizon (15 years), backward induction
# Julia arrays start at 1, so V[1] is year 0 and V[T+1] is "after the horizon"
function solve(penalty, transition)
    V = [Dict(s => 0.0 for s in states) for t in 1:(T + 1)]  # all start at 0
    policy = [Dict{Tuple{Int,Int,Int},Symbol}() for t in 1:T]
    for t in T:-1:1  # work backwards from the last year
        for s in states
            P, E, u = s
            best_val = -Inf
            best_a = :wait
            for a in actions(s)
                u_next = next_u(u, a)
                # expected value of next year's state
                future = sum(prob * V[t + 1][(P2, E2, u_next)] for (P2, E2, prob) in transition(P,E))
                value_a = reward(s, a, penalty) + γ * future  # Bellman equation
                if value_a > best_val
                    best_val = value_a
                    best_a = a
                end
            end
            V[t][s] = best_val
            policy[t][s] = best_a
        end
    end
    return V, policy
end

# ###### Penalty Sweep ######
# # Smallest number of ready blocks (empty queue, year 0) at which the policy builds
# function threshold(policy)
#     for E in 0:P0
#         if policy[1][(0, E, -1)] == :build
#             return E
#         end
#     end
#     return nothing      # never builds at this penalty
# end

# penalties = [10, 25, 50, 75, 100, 150, 200, 400, 800]   # $M per block-year
# for pen in penalties
#     V, policy = solve(pen)
#     println(pen, " => ", threshold(policy))
# end

# ###### Year-0 decision with a full queue ######
# s0 = (10, 0, -1)
# for pen in [50, 100, 150, 175, 200, 400]
#     V, policy = solve(pen)
#     println(pen, " => ", policy[1][s0])
# end

# ###### Compare wait vs. build values at year 0 ######
# function q_values(s, penalty, V)
#     P, E, u = s
#     Dict(a => reward(s, a, penalty) + γ * sum(prob * V[2][(P2, E2, next_u(u, a))]
#          for (P2, E2, prob) in queue_transitions(P, E)) for a in actions(s))
# end
# for pen in [175, 200]
#     V, policy = solve(pen)
#     println(pen, " => ", q_values(s0, pen, V))
# end

# ##### Year-0 decision: Phase 1 vs. Phase 2 #####
# s0 = (10, 0, -1)
# for pen in [50, 100, 150, 175, 200, 250, 300, 400]
#     V1, pol1 = solve(pen, queue_transitions)   # Phase 1: θ known
#     V2, pol2 = solve(pen, queue_transitions_bayes)  # Phase 2: θ learned
#     println(pen, "   Phase 1: ", pol1[1][s0], "   Phase 2: ", pol2[1][s0])
# end

using Random

######## Simulation: run one 15-year world under a given policy #########
# choose(t, s) returns :wait or :build; θ is the true (hidden) completion rate
function simulate(choose, θ, penalty, rng)
    P, E, u = P0, 0, -1      # start: full queue, nothing ready to energize, no upgrade
    total = 0.0
    for t in 1:T
        s = (P, E, u)
        a = choose(t, s)
        total += γ^(t - 1) * reward(s, a, penalty)
        k = 0       # blocks that become ready this year
        w = 0       # blocks that withdraw this year
        for b in 1:P
            if rand(rng) < ρ_RESOLVE  # block resolves this year
                if rand(rng) < θ      # ... and it's real (ready to energize)
                    k += 1
                else
                    w += 1
                end
            end
        end
        P, E, u = P - k - w, E + k, next_u(u, a)
    end
    return -total       # cost in $M, as a positive number
end

using Distributions, Statistics

build_now(t, s) = s[3] == -1 ? :build : :wait   # baseline: build immediately

####### Evaluate a policy across N simulated worlds ######
function evaluate(choose, penalty; N = 10_000)
    costs = zeros(N)
    for i in 1:N
        rng = MersenneTwister(i)     # same seed per world for every policy
        θ = rand(rng, Beta(α0, β0))  # this world's true completion rate
        costs[i] = simulate(choose, θ, penalty, rng)
    end
    return mean(costs), quantile(costs, 0.9)  # average cost and 90th-percentile cost
end

# for pen in [175, 200, 250]
#     V1, pol1 = solve(pen, queue_transitions)
#     V2, pol2 = solve(pen, queue_transitions_bayes)
#     phase1(t, s) = pol1[t][s]
#     phase2(t, s) = pol2[t][s]
#     println("Penalty ", pen)
#     for (name, f) in [("  Build now", build_now), ("  Phase 1", phase1), ("  Phase 2", phase2)]
#         m, p90 = evaluate(f, pen)
#         println(name, ": mean = ", round(m, digits = 1), ",  P90 = ", round(p90, digits = 1))
#     end
# end