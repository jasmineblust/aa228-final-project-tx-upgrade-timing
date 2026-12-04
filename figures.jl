include("phase2.jl")     # loads the model (evaluation loop commented out)
using Plots

####### Figure 1: build threshold vs. cost of delayed interconnection #########

# Smallest ready load (empty queue, year 0) at which the policy builds
function threshold(policy)
    for E in 0:P0
        if policy[1][(0, E, -1)] == :build
            return E
        end
    end
    return missing    # never builds at this penalty
end

pens = 10 .^ range(1, log10(25_000), length = 80)   # $M penalty per block-year, log-spaced
ths  = [threshold(solve(p, queue_transitions)[2]) for p in pens]

x = pens ./ 100       # convert to $M per MW-year
y = [ismissing(t) ? NaN : 100 * t for t in ths]   # convert blocks to MW

fig1 = plot(x, y, seriestype = :steppost, lw = 3, label = "Build threshold",
            xscale = :log10, xlims = (0.1, 300),
            xticks = ([0.1, 1, 10, 100], ["0.1", "1", "10", "100"]),
            xlabel = "Cost of delayed interconnection (\$M per MW-year, log scale)",
            ylabel = "Ready load that triggers build (MW)",
            ylims = (0, 800), legend = :topright,
            size = (800, 500), guidefontsize = 12, tickfontsize = 10,
            legendfontsize = 9, left_margin = 5Plots.mm, bottom_margin = 5Plots.mm)
vspan!(fig1, [1.65, 1.8], alpha = 0.25, label = "Lease-revenue anchor")
vline!(fig1, [6.9], ls = :dash, label = "Compute-revenue anchor")
hline!(fig1, [200], ls = :dot, color = :gray, label = "Existing spare capacity")
vline!(fig1, [209], ls = :dashdot, label = "Value of lost load (upper bound)")
savefig(fig1, "fig_threshold.png")

####### Figure 2: simulated mean and P90 cost by policy #########
policy_names = ["Build now", "Phase 1 (θ known)", "Phase 2 (θ learned)"]
pens2 = 150:5:320     # $M per block-year, around the disagreement band
mean_c = zeros(length(pens2), 3)
p90_c = zeros(length(pens2), 3)
disagree = falses(length(pens2))
s0 = (10, 0, -1)

act = fill(:wait, length(pens2), 3)   # year-0 action of each policy at each penalty

for (i, pen) in enumerate(pens2)
    _, pol1 = solve(pen, queue_transitions)
    _, pol2 = solve(pen, queue_transitions_bayes)
    disagree[i] = pol1[1][s0] != pol2[1][s0]     # do year-0 decisions differ?
    act[i, 1] = :build      # Build now always builds
    act[i, 2] = pol1[1][s0]
    act[i, 3] = pol2[1][s0]
    policies = [build_now, (t, s) -> pol1[t][s], (t, s) -> pol2[t][s]]
    for j in 1:3
        mean_c[i, j], p90_c[i, j] = evaluate(policies[j], pen; N = 5_000)
    end
end

xx   = pens2 ./ 100       # $M per MW-year
band = xx[disagree]
styles = [:solid :dash :solid]     # dashed so Phase 1 shows where it overlaps Build now

# Insert a gap (NaN) wherever a policy's year-0 action switches, so jumps aren't drawn as slopes
function break_at_switch(x, y, acts)
    xs, ys = Float64[], Float64[]
    for i in eachindex(x)
        if i > 1 && acts[i] != acts[i - 1]
            push!(xs, NaN); push!(ys, NaN)
        end
        push!(xs, x[i]); push!(ys, y[i])
    end
    return xs, ys
end

lstyle = [:solid, :dash, :solid]   # Phase 1 dashed (indexed in original order)
order = [1, 3, 2]   # draw Phase 1 last so its dashed line sits on top
pA = plot(xx, mean_c[:, order], label = permutedims(policy_names[order]), lw = 3,
          ls = [:solid :solid :dash], ylabel = "Mean cost (\$M)", title = "Expected cost",
          legend = :topleft)
pB = plot(xx, p90_c[:, order], label = permutedims(policy_names[order]), lw = 3,
          ls = [:solid :solid :dash], ylabel = "90th-percentile cost (\$M)",
          title = "Tail risk (worst 10%)", legend = false)
half = (xx[2] - xx[1]) / 2      # half a grid step
lo, hi = minimum(band) - half, maximum(band) + half
vspan!(pA, [lo, hi], alpha = 0.15, color = :gray, label = "Year-0 decisions differ")
vspan!(pB, [lo, hi], alpha = 0.15, color = :gray, label = "")

fig2 = plot(pA, pB, layout = (1, 2), size = (1100, 450),
            xlabel = "Cost of delayed interconnection (\$M per MW-year)",
            guidefontsize = 11, tickfontsize = 10, legendfontsize = 9,
            left_margin = 6Plots.mm, bottom_margin = 6Plots.mm)
savefig(fig2, "fig_simulation.png")