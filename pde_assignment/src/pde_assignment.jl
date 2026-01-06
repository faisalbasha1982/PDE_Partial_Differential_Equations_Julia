## Dirichlet boundary conditions
## Loading packages

using OrdinaryDiffEq, ModelingToolkit, MethodOfLines, DomainSets
using Plots, Printf

# Parameters, variables, and derivatives
@parameters t x
@variables Ψ_real(..) Ψ_imag(..)

Dt = Differential(t)
Dxx = Differential(x)^2

V(x) = 0

# 1D PDE and boundary conditions
#du/dt = d^u/dx^2

eqs = [
    Dt(Ψ_real(t, x)) ~ Dxx(Ψ_imag(t, x)) + V(x) * Ψ_imag(t, x),
    Dt(Ψ_imag(t, x)) ~ -Dxx(Ψ_real(t, x)) - V(x) * Ψ_real(t, x)
]


bcs = [
    Ψ_real(0,x) ~ sin(2*pi*x),
    Ψ_imag(0,x) ~ x,

    Ψ_real(t,0) ~ 0,
    Ψ_real(t,1) ~ 0,
    Ψ_imag(t,0) ~ 0,
    Ψ_imag(t,1) ~ 1
]


# Space and time domains
domains = [t ∈ Interval(0.0, 1.0),
           x ∈ Interval(0.0, 1.0)]

# PDE system
@named pdesys = PDESystem(eqs, bcs, domains, [t, x], [Ψ_real(t, x), Ψ_imag(t,x)])

# Method of lines discretization (Reference: http://www.pdecomp.net/Scholarpedia/MOLfinal.pdf)
N = 100
dx = 1.0 / (N - 1)

discretization = MOLFiniteDifference([x => dx], t)

# Convert the PDE problem into an ODE problem
prob = discretize(pdesys,discretization)

# Solve ODE problem
sol = solve(prob, Tsit5(), saveat=0.2)

t_points = sol[t]
x_points = 0:dx:1

ψ_real_sol = sol[Ψ_real(t, x)]
ψ_imag_sol = sol[Ψ_imag(t, x)]

anim_real = @animate for i in 1:length(t_points)
    plot(x_points, ψ_real_sol[i, :], 
         xlims=(0, 1), ylims=(-1.5, 1.5),
         xlabel="Position x", 
         ylabel="Real(ψ(t,x))",
         title=@sprintf("Real Part of Wave Function (t = %.2f)", t_points[i]),
         legend=false,
         linewidth=2,
         color=:blue)
end

anim_imag = @animate for i in 1:length(t_points)
    plot(x_points, ψ_imag_sol[i, :], 
         xlims=(0, 1), ylims=(-1.5, 1.5),
         xlabel="Position x", 
         ylabel="Imag(ψ(t,x))",
         title=@sprintf("Imaginary Part of Wave Function (t = %.2f)", t_points[i]),
         legend=false,
         linewidth=2,
         color=:red)
end

anim_both = @animate for i in 1:length(t_points)
    p1 = plot(x_points, ψ_real_sol[i, :], 
              xlims=(0, 1), ylims=(-1.5, 1.5),
              xlabel="Position x", 
              ylabel="Amplitude",
              title=@sprintf("Wave Function at t = %.2f", t_points[i]),
              label="Real part",
              linewidth=2,
              color=:blue)
    
    plot!(p1, x_points, ψ_imag_sol[i, :], 
          label="Imaginary part",
          linewidth=2,
          color=:red)
end

gif(anim_real, "schrodinger_real_part.gif", fps=15)
gif(anim_imag, "schrodinger_imag_part.gif", fps=15)
gif(anim_both, "schrodinger_both_parts.gif", fps=15)

println("Animations created successfully!")
println("Files saved:")
println("  - schrodinger_real_part.gif")
println("  - schrodinger_imag_part.gif")
println("  - schrodinger_both_parts.gif")

time_indices = [1, length(t_points)÷4, length(t_points)÷2, 3*length(t_points)÷4, length(t_points)]

p_real = plot(xlabel="Position x", ylabel="Real(ψ(t,x))", title="Real Part Evolution")
for idx in time_indices
    plot!(p_real, x_points, ψ_real_sol[idx, :], 
          label=@sprintf("t = %.2f", t_points[idx]),
          linewidth=2)
end

p_imag = plot(xlabel="Position x", ylabel="Imag(ψ(t,x))", title="Imaginary Part Evolution")
for idx in time_indices
    plot!(p_imag, x_points, ψ_imag_sol[idx, :], 
          label=@sprintf("t = %.2f", t_points[idx]),
          linewidth=2)
end

savefig(p_real, "real_part_evolution.png")
savefig(p_imag, "imag_part_evolution.png")

println("Static plots saved:")
println("  - real_part_evolution.png")
println("  - imag_part_evolution.png")

norms = [sum(abs2.(ψ_real_sol[i, :]) .+ abs2.(ψ_imag_sol[i, :])) * dx for i in 1:length(t_points)]
println("\nNorm conservation check:")
println("Initial norm: ", norms[1])
println("Final norm: ", norms[end])
println("Norm change: ", abs(norms[1] - norms[end]))