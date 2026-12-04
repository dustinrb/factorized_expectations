# Figures of the paper from the CSV files written by water.py, stilbene.py, fe4s4.py
# and gate_counts.py.
#
#   julia --project=plots plots/make_figures.jl [results_dir] [figures_dir]
#
# Output (figures_dir, default "figures"):
#   fig1_hardware.pdf     Fig. 1c-e   QPU energies and 1-/2-body errors (panels a-b are drawings)
#   fig2_interpolation.pdf Fig. 2     mixing noise-free and QPU one-/two-body errors (water)
#   fig3_compilation.pdf  Fig. 3      depolarizing noise vs. compilation, gate counts (water)
#   models.pdf            SI Fig. S1  model noise, all three molecules
#   term_analysis.pdf     SI Fig. S2  one-/two-body errors under model noise
#
# A figure whose data is missing (e.g. no QPU run, no gate_counts.csv) is skipped; the rest are built.

using CairoMakie
using CSV
using ColorSchemes
using DataFrames
using LaTeXStrings
using MakieExtra: zoom_lines!

const RESULTS = length(ARGS) >= 1 ? ARGS[1] : "data"
const FIGURES = length(ARGS) >= 2 ? ARGS[2] : "figures"
mkpath(FIGURES)

# ----------------------------------------------------------------------------------
# Settings
# ----------------------------------------------------------------------------------
const WONG = Makie.wong_colors()
const COLORS = colorschemes[:rainbow]
const C_VALID, C_RANDOM, C_POSTSELECT, C_RECOVERY = WONG[1], WONG[2], WONG[3], WONG[4]

const STILBENE = "sing_090_1414"
const WATER_QPU = "hardware_agg_diamond"
const STILBENE_QPU = "_hardware_diamond_n1000000"
const FES_QPU = "fe4s4_ibm_boston_hardware_diamond_n4000000"
# [4Fe-4S] exact reference relative to RHF, read off a published figure (not computed here)
const FES_E_GS = -0.7

# Fig. 2: grid resolution, largest noise fraction, and the correction that is mixed
const INTERP_POINTS = 200
const INTERP_MAX = 0.15
const INTERP_CORRECTION = "None"

# Computer Modern like the paper if installed, otherwise Makie's bundled fonts
function pick_font(name, fallback)
    try
        Makie.to_font(name)
        return name
    catch
        return fallback
    end
end
const FONTS = (;
    regular = pick_font("CMU Serif", "TeX Gyre Heros Makie"),
    bold = pick_font("CMU Serif Bold", "TeX Gyre Heros Makie Bold"),
    italic = pick_font("CMU Serif Italic", "TeX Gyre Heros Makie Italic"),
    bold_italic = pick_font("CMU Serif Bold Italic", "TeX Gyre Heros Makie Bold Italic"),
)

make_theme(fontsize, fonts) = Theme(
    fontsize = fontsize,
    fonts = fonts,
    Axis = (
        xtickalign = 1, ytickalign = 1, xticksize = 4, yticksize = 4,
        titlealign = :left, spinewidth = 1.0, xtickwidth = 1.0, ytickwidth = 1.0,
    ),
    Legend = (rowgap = -6, colgap = -6),
    markersize = 8,
)
set_theme!(make_theme(10, FONTS))

# ----------------------------------------------------------------------------------
# Data
# ----------------------------------------------------------------------------------
path(name) = joinpath(RESULTS, name)
read_csv(name) = DataFrame(CSV.File(path(name)))

"Energy of a reference row such as `water_HF`."
reference_energy(df, sampler) = only(subset(df, :sampler => s -> s .== sampler)).E

"""Offset every `term` to the reference selected by `filters` (one row per rotation)."""
function offset_to_ref(df, filters...)
    reference_df = subset(df, filters...)
    select!(reference_df, :rot, :term => :term_ref, :term_std => :term_std_ref)
    if maximum(df.rot) + 1 != nrow(reference_df)
        error("Reference criteria must select exactly one row per rotation")
    end
    df = leftjoin(df, reference_df, on = [:rot])
    df[!, :dterm] .= df.term .- df.term_ref
    df
end

"Per-rotation terms of the cov file, offset to the reference selected by `filters`."
function load_terms(name, filters...)
    terms = read_csv(name)
    terms.term[terms.rot .> 0] .= terms.term[terms.rot .> 0] ./ 2
    return offset_to_ref(terms, filters...)
end

function load_energies(name, hf_sampler)
    df = read_csv(name)
    e_hf = reference_energy(df, hf_sampler)
    df.E_abs = df.E
    df.E .-= e_hf
    return df, e_hf
end

# ----------------------------------------------------------------------------------
# Helpers
# ----------------------------------------------------------------------------------
max_amp(x) = (m = maximum(abs.(x)); isnan(m) ? 0.0 : m)
function bar_lims!(ax, d...; scale = 1.1)
    m = maximum([max_amp(_d) for _d in d])
    ylims!(ax, [-m * scale, m * scale])
end

"One- and two-body error, summed over rotations, for every (sampler, noise, correction, k)."
function get_term_error(df::DataFrame)::DataFrame
    join_key = [:sampler, :noise, :correction, :k]
    one_body = combine(
        groupby(select(subset(df, :rot => r -> r .== 0), join_key..., :dterm), join_key),
        :dterm => sum => :dterm,
    )
    two_body = combine(
        groupby(select(subset(df, :rot => r -> r .!= 0), join_key..., :dterm), join_key),
        :dterm => sum => :dterm,
    )
    leftjoin(one_body, two_body, on = join_key, renamecols = ("_one_body" => "_two_body"))
end

"One-body and (summed) two-body contributions with their uncertainties."
function term_error_table(df)
    join_key = [:sampler, :noise, :correction, :k]
    exclude = [:rot, :corr, :dcorr, :overlap, :occ_dev, :occ_spread, :term_ref, :term_std_ref]

    one_body = subset(df, :rot => r -> r .== 0)
    one_body.term_std .= sqrt.(one_body.term_std)
    one_body.abs_dterm = abs.(one_body.dterm)
    select!(one_body, Not(intersect(exclude, propertynames(one_body))))
    one_body = select(one_body, join_key..., :term, :dterm, :term_std, :nsamples, :abs_dterm)

    two_body = select(subset(df, :rot => r -> r .!= 0), join_key..., :term, :dterm, :term_std, :nsamples)
    two_body = combine(
        groupby(two_body, join_key),
        :term => sum => :term,
        :dterm => sum => :dterm,
        :dterm => (x -> sum(abs.(x))) => :abs_dterm,
        :term_std => (x -> sum(0.25 .* x)^0.5) => :term_std,
        :nsamples => sum => :nsamples,
    )
    table = leftjoin(one_body, two_body, on = join_key, renamecols = ("_1b" => "_2b"))
    table.term_std = sqrt.(table.term_std_1b .^ 2 + table.term_std_2b .^ 2)
    return table
end

# ----------------------------------------------------------------------------------
# Fig. 1c-e: QPU energies and one-/two-body errors
# ----------------------------------------------------------------------------------
function plot_hardware!(F, denergy; SAMPLER, NOISE, FCI_ref = nothing, w = 0.6, lw = 1)
    labels = [("r", "None"), ("p", "postselect"), ("c", "recovery")]
    colors = [C_RANDOM, C_POSTSELECT, C_RECOVERY]
    ax = Axis(
        F, xticks = (1:3, [l[1] for l in labels]), ylabel = L"E - E_{ref}~[E_h]",
    )
    hlines!(ax, 0.0, color = :gray35, linewidth = lw)
    for (i, (_, correction)) in enumerate(labels)
        df = subset(
            denergy,
            :sampler => s -> s .== SAMPLER,
            :noise => n -> n .== NOISE,
            :correction => c -> c .== correction,
        )
        barplot!(ax, [i], [df.E[1]], color = colors[i], width = w)
        errorbars!(ax, [i], [df.E[1]], [df.E_std[1]], whiskerwidth = 8, color = :gray25, linewidth = lw)
    end
    isnothing(FCI_ref) || hlines!(ax, FCI_ref, linestyle = :dash, color = WONG[1], linewidth = lw)
    ax.xautolimitmargin = (0.12, 0.12)
    return ax
end

function plot_errors_hardware!(F, df_base; w = 0.3, bar_lims_scale = 1.2, lw = 1)
    gl = GridLayout(F)
    ax_raw = Axis(
        gl[1, 1], xticks = ([1], ["r"]), ylabel = L"E_{1,2} - E_{1,2~ref}~[E_h]",
        yautolimitmargin = (0.15, 0.15),
    )
    xlims!(ax_raw, 0.5, 1.5)
    ax = Axis(
        gl[1, 2], xticks = (2:3, ["p", "c"]), yaxisposition = :right,
        yautolimitmargin = (0.15, 0.15),
    )
    xlims!(ax, 1.5, 3.5)
    hlines!(ax_raw, 0.0, color = :gray35, linewidth = lw)
    hlines!(ax, 0.0, color = :gray35, linewidth = lw)

    df_base.term = df_base.dterm  # plot deviations from the reference
    table = term_error_table(df_base)

    function bars!(axis, x, correction, color)
        df = subset(table, :correction => c -> c .== correction)
        barplot!(axis, [x - w / 2], df.term_1b, width = w,
                 color = Pattern("/", linecolor = color), strokecolor = color, strokewidth = 1)
        errorbars!(axis, [x - w / 2], df.term_1b, df.term_std_1b,
                   whiskerwidth = 8, color = :gray25, linewidth = lw)
        barplot!(axis, [x + w / 2], df.term_2b, width = w,
                 color = Pattern("x", linecolor = color), strokecolor = color, strokewidth = 1)
        errorbars!(axis, [x + w / 2], df.term_2b, df.term_std_2b,
                   whiskerwidth = 8, color = :gray25, linewidth = lw)
        return df
    end

    raw = bars!(ax_raw, 1, "None", C_RANDOM)
    bar_lims!(ax_raw, raw.term_1b, raw.term_2b; scale = bar_lims_scale)
    post = bars!(ax, 2, "postselect", C_POSTSELECT)
    rec = bars!(ax, 3, "recovery", C_RECOVERY)
    bar_lims!(ax, rec.term_1b, rec.term_2b, post.term_1b, post.term_2b; scale = bar_lims_scale)

    colsize!(gl, 1, Relative(1 / 3))
    colsize!(gl, 2, Relative(2 / 3))
    colgap!(gl, 6)
    return gl, ax_raw, ax
end

function fig1_hardware(water_df, water_terms, stilbene_df, stilbene_terms, fes_df, fes_terms,
                       e_fci_water, e_fci_stilbene; label_height = 12)
    fig = Figure(size = (4.5 * 72, 5.2 * 72), px_per_unit = 300 / 72, figure_padding = 2)
    grid = GridLayout(fig[1, 1], alignmode = Outside())

    rows = [
        ("c) water", water_df, water_terms, WATER_QPU, "None", e_fci_water, :water),
        ("d) stilbene (90°)", stilbene_df, stilbene_terms, STILBENE, STILBENE_QPU, e_fci_stilbene, :stilbene),
        ("e) [4Fe–4S]", fes_df, fes_terms, "hardware", FES_QPU, FES_E_GS, :fes),
    ]
    energy_axes = []
    for (i, (label, edf, tdf, sampler, noise, e_gs, _)) in enumerate(rows)
        r = 2i - 1
        Label(grid[r, 1:2, Makie.GridLayoutBase.Outer()], label, halign = :left, font = :bold)
        ax = plot_hardware!(grid[r + 1, 1], edf; SAMPLER = sampler, NOISE = noise, FCI_ref = e_gs)
        ax.yautolimitmargin = i == 2 ? (0.2, 0.4) : (0.2, 0.2)
        push!(energy_axes, ax)
        terms = subset(tdf, :noise => n -> n .== noise)
        i == 1 && (terms = subset(terms, :sampler => s -> s .== sampler))
        _, ax_raw, ax_corr = plot_errors_hardware!(grid[r + 1, 2], terms)
        ax_corr.ytickformat = vals -> begin
            labels = Makie.get_ticklabels(Makie.automatic, vals)
            width = maximum(length, labels)
            [" "^(width - length(l)) * l for l in labels]
        end
        ax.yticklabelspace = ax_raw.yticklabelspace = 16.0
    end
    Legend(
        grid[7, 1:2],
        [LineElement(color = C_VALID, linestyle = :dash), PolyElement(color = :grey),
         PolyElement(color = Pattern("/", linecolor = :grey), strokecolor = :grey, strokewidth = 1),
         PolyElement(color = Pattern("x", linecolor = :grey), strokecolor = :grey, strokewidth = 1)],
        [L"E_{gs}", "total", "1-body", "2-body"],
        patchsize = (10, 10), tellheight = true, tellwidth = false, orientation = :horizontal,
        colgap = 10, margin = [0, 0, 0, 0], framevisible = false,
    )
    colsize!(grid, 2, Relative(1.8 / 3))
    for r in (1, 3, 5)
        rowsize!(grid, r, Fixed(label_height))
    end
    rowgap!(grid, 6)
    resize_to_layout!(fig)
    return fig
end

# ----------------------------------------------------------------------------------
# Fig. 2: mixing noise-free and QPU one-/two-body errors
# ----------------------------------------------------------------------------------
function fig2_interpolation(water_terms, e_gs)
    function select_terms(sampler)
        t = subset(
            water_terms,
            :correction => c -> c .== INTERP_CORRECTION,
            :noise => n -> n .== "None",
            :sampler => s -> s .== sampler,
            :k => k -> k .== 0.0,
        )
        sort!(t, :rot)
    end
    prop(e...) = sqrt(sum(_e^2 for _e in e))

    a, b = select_terms("sampler_high"), select_terms(WATER_QPU)
    a_1b, a_2b = a.dterm[1], sum(a.dterm[2:end])
    b_1b, b_2b = b.dterm[1], sum(b.dterm[2:end])

    x = range(0, INTERP_MAX, length = INTERP_POINTS)  # two-body noise fraction
    y = range(0, INTERP_MAX, length = INTERP_POINTS)  # one-body noise fraction
    z = [((1 - yi) * a_1b + yi * b_1b) + ((1 - xi) * a_2b + xi * b_2b) for xi in x, yi in y]

    zmin, zmax = extrema(z)
    lim = max(abs(zmin), abs(zmax))

    fig = Figure(size = (72 * 4, 72 * 3))
    ax = Axis(
        fig[1, 1], xlabel = L"\nu_{2}~\text{(two-body factors)}", ylabel = L"\nu_{1}~\text{(one-body factor)}",
        aspect = 1, xticks = 0:0.05:INTERP_MAX, yticks = 0:0.05:INTERP_MAX, xticklabelrotation = π / 4,
    )
    xlims!(ax, 0, INTERP_MAX)
    ylims!(ax, 0, INTERP_MAX)
    surf = heatmap!(ax, x, y, z, colormap = Reverse(:RdBu), colorrange = (-lim, lim))
    for (level, style, label) in ((e_gs, :solid, L"E_{gs}"), (0.0, :dash, L"E_{ref}"))
        if zmin < level < zmax
            contour!(ax, x, y, z, levels = [level, level + 0.01],
                     color = [(:black, 1.0), (:green, 0.0)], linewidth = 2.0, linestyle = style,
                     labelsize = 12, labels = true, labelformatter = lvl -> label, enable_depth = true)
        end
    end
    # Region markers of the paper: (a) below E_ref but variational, (b) non-variational
    text!(ax, 0.124, 0.0685, text = L"(a)", align = (:center, :center))
    text!(ax, 0.1145, 0.020, text = L"(b)", align = (:center, :center))
    Colorbar(fig[1, 2], surf, label = L"E(\nu_1, \nu_2) - E_{ref}\ [E_h]", tellheight = false,
             tickformat = "{: .1f}")
    colgap!(fig.layout, 8)
    colsize!(fig.layout, 1, Aspect(1, 1))
    println("Fig. 2: E(0,0) = $(z[1, 1]),  E(max,max) = $(z[end, end]),  E_gs = $e_gs")
    return fig
end

# ----------------------------------------------------------------------------------
# Fig. 3: circuit-level depolarizing noise for three compilations
# ----------------------------------------------------------------------------------
function fig3_compilation(water_df, water_terms, gate_counts, e_gs; norb = 7)
    COMPILATIONS = [("simulator_noop", "no", WONG[1]), ("simulator", "low", WONG[2]),
                    ("simulator_pre_init", "high", WONG[3])]
    correction = "postselect"
    kmax = 0.15

    fig = Figure(size = (3.5 * 72, 7 * 72))

    # a) energy
    ax_sim = Axis(fig[1, 1], xlabel = L"\nu_{per\ gate}")
    hlines!(ax_sim, 0.0, color = :gray35, linewidth = 1)
    hlines!(ax_sim, e_gs, label = L"E_{gs}", linestyle = :dash, color = C_RECOVERY)
    for (sampler, label, color) in COMPILATIONS
        d = subset(water_df, :sampler => s -> s .== sampler, :noise => n -> n .== "sim_dep",
                   :correction => c -> c .== correction, :k => k -> k .<= kmax)
        sort!(d, :k)
        scatterlines!(ax_sim, d.k, d.E, label = label, color = color)
        errorbars!(ax_sim, d.k, d.E, d.E_std, whiskerwidth = 8, linewidth = 1, color = color)
    end
    ylims!(ax_sim, nothing, 2)
    xlims!(ax_sim, nothing, kmax)

    # one-/two-body errors
    term_err = subset(get_term_error(water_terms), :correction => c -> c .== correction,
                      :noise => n -> n .== "sim_dep", :k => k -> k .<= kmax)
    ax = Axis(fig[2, 1], xlabel = L"\nu_{per\ gate}")
    hlines!(ax, 0.0, color = :gray35, linewidth = 1)
    for (sampler, _, color) in COMPILATIONS
        d = sort(subset(term_err, :sampler => s -> s .== sampler), :k)
        lines!(ax, d.k, d.dterm_one_body, linestyle = :solid, color = color)
        lines!(ax, d.k, d.dterm_two_body, linestyle = :dash, color = color)
    end
    linkxaxes!(ax, ax_sim)
    ax_sim.xlabelvisible = false
    ax_sim.xticklabelsvisible = false

    # b) two-qubit gates per Hamiltonian term
    water_gates(variant) = sort(
        subset(gate_counts, :sys => s -> s .== "water", :variant => v -> v .== variant), :rot,
    )
    brick, diamond = water_gates("brick"), water_gates("diamond")
    ax_bar = Axis(fig[3, 1], xlabel = L"k", xticks = [1, 9, 18, 27])
    scatterlines!(ax_bar, brick.rot .+ 1, fill(2 * norb * (norb - 1), nrow(brick)),
                  marker = :utriangle, color = WONG[1])  # unoptimized: 2M(M-1) per circuit
    scatterlines!(ax_bar, brick.rot .+ 1, brick[!, "2q_ops"], marker = :utriangle, color = WONG[2])
    scatterlines!(ax_bar, diamond.rot .+ 1, diamond[!, "2q_ops"], marker = :utriangle, color = WONG[3])

    Label(fig[1, 0], text = L"E - E_{ref}~[E_h]", rotation = π / 2, tellheight = false)
    Label(fig[2, 0], text = L"E_{1,2} - E_{1,2~ref}~[E_h]", rotation = π / 2, tellheight = false)
    Label(fig[3, 0], text = "CZ gates", rotation = π / 2, tellheight = false)
    Label(fig[1, 0], text = "a)", tellwidth = true, tellheight = false, halign = :left, valign = :top, font = :bold)
    Label(fig[3, 0], text = "b)", tellwidth = true, tellheight = false, halign = :left, valign = :top, font = :bold)

    Legend(
        fig[4, 0:1],
        [LineElement(color = C_RECOVERY, linestyle = :dash), LineElement(color = :white),
         [LineElement(color = c, linestyle = ls) for (_, _, c) in COMPILATIONS for ls in (:solid, :dash)]...],
        [L"E_{gs}", "",
         ["$(kind)-body, $(label) opt." for (_, label, _) in COMPILATIONS for kind in ("1", "2")]...],
        framevisible = false, tellwidth = false, nbanks = 2, colgap = 12, padding = (0, 0, 0, 0),
        margin = (0, 0, -10, 0),
    )
    rowgap!(fig.layout, 16)
    rowgap!(fig.layout, 1, 0)
    rowgap!(fig.layout, 3, -8)
    rowsize!(fig.layout, 4, Fixed(70))
    colgap!(fig.layout, 0, 8)
    return fig
end

# ----------------------------------------------------------------------------------
# SI: model noise
# ----------------------------------------------------------------------------------
function plot_energies!(ax, df; sampler = "simulated", noise = "readout", max_k = Inf)
    d = subset(df, :sampler => s -> s .== sampler, :noise => s -> s .== "valid",
               :correction => c -> in.(c, Ref(["postselect", "None"])), :k => k -> k .<= max_k)
    sort!(d, :k)
    lines!(ax, d.k, d.E; label = "valid random", color = :grey)

    for (correction, color, label, marker, style) in (
        ("postselect", C_POSTSELECT, "postselect", :rect, :dash),
        ("recovery", C_RECOVERY, "recovery", :diamond, :dot),
    )
        d = subset(df, :sampler => s -> s .== sampler, :noise => s -> s .== noise,
                   :correction => c -> c .== correction, :k => k -> k .<= max_k)
        sort!(d, :k)
        scatterlines!(ax, d.k, d.E, label = label, color = color, marker = marker, markersize = 6, linestyle = style)
        errorbars!(ax, d.k, d.E, d.E_std, whiskerwidth = 8, color = color)
    end
end

# The SI figures are set in a sans-serif font with plain-text labels, as in the paper
const SANS_THEME = make_theme(8, (; regular = "TeX Gyre Heros Makie", bold = "TeX Gyre Heros Makie Bold",
                                   italic = "TeX Gyre Heros Makie Italic", bold_italic = "TeX Gyre Heros Makie Bold Italic"))
const E_LABEL = rich("E − E", subscript("HF", font = :italic), " (Eh)")

models(args...) = with_theme(() -> _models(args...), SANS_THEME)
term_analysis(args...) = with_theme(() -> _term_analysis(args...), SANS_THEME)

function _models(water_df, stilbene_df, fes_df)
    fig = Figure(size = (7.5 * 72, 6 * 72))
    panels = [
        ("a) water (10e,7o)", water_df, "simulated", 0.4),
        ("b) stilbene (14e,14o)", stilbene_df, STILBENE, 0.3),
        ("c) [4Fe4S] (54e,36o)", fes_df, "simulated", 0.2),
    ]
    first_axis = nothing
    for (col, (title, df, sampler, inset_k)) in enumerate(panels)
        ax = Axis(fig[1, col], title = title, xlabel = L"k", ylabel = E_LABEL)
        plot_energies!(ax, df; sampler)
        inset = Axis(fig[2, col], xlabel = L"k", ylabel = E_LABEL)
        plot_energies!(inset, df; sampler, max_k = inset_k)
        inset.width = Relative(0.8)
        zoom_lines!(inset, ax)
        col == 1 && (first_axis = ax)
    end
    Legend(fig[3, 1:3], first_axis, tellwidth = false, tellheight = true, orientation = :horizontal,
           rowgap = -6, colgap = 12, margin = [0, 0, 0, 0], padding = [0, 0, 0, 0],
           framevisible = false, nbanks = 2)
    rowgap!(fig.layout, 1, 12)
    rowsize!(fig.layout, 1, Auto(1.5))
    return fig
end

function plot_terms_k!(F, terms; title = nothing)
    ax = Axis(F, xlabel = "k", ylabel = "ΔE (Eh)")
    isnothing(title) || (ax.title = title)
    errors = get_term_error(terms)
    for (correction, color, name) in (("recovery", C_RECOVERY, "rec."), ("postselect", C_POSTSELECT, "post."))
        d = subset(errors, :noise => x -> x .== "readout", :correction => x -> x .== correction)
        lines!(ax, d.k, d.dterm_one_body, color = color, label = "$name 1-body")
        lines!(ax, d.k, d.dterm_two_body, color = color, label = "$name 2-body", linestyle = :dash)
        if correction == "postselect" && any(isnan, d.dterm_two_body)
            # too few post-selected samples: show random valid noise instead
            v = subset(errors, :noise => x -> x .== "valid", :correction => x -> x .== "None",
                       :k => k -> k .> 0.15)
            lines!(ax, v.k, v.dterm_two_body, color = C_POSTSELECT, linestyle = :dot, label = "valid 2-body")
        end
    end
    return ax
end

function _term_analysis(water_terms, stilbene_terms, fes_terms)
    fig = Figure(size = (7.5 * 72, 4.0 * 72))
    plot_terms_k!(fig[1, 1], subset(water_terms, :sampler => s -> s .== "simulated"); title = "a) water errors")
    plot_terms_k!(fig[1, 2], stilbene_terms; title = "b) stilbene errors")
    ax = plot_terms_k!(fig[1, 3], fes_terms; title = "c) [4Fe4S] errors")
    Legend(fig[2, 1:3], [ax], orientation = :horizontal, nbanks = 2, colgap = 12,
           framevisible = false, merge = true)
    return fig
end

# ----------------------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------------------
const SKIPPED = String[]

"Build one figure; a failure (typically missing data, e.g. no QPU run) skips only that figure."
function build(name, f)
    try
        fig = f()
        save(joinpath(FIGURES, name), fig)
        println("wrote ", joinpath(FIGURES, name))
    catch e
        push!(SKIPPED, name)
        println("SKIPPED $name: ", first(split(sprint(showerror, e), '\n')))
    end
end

water_df, e_hf_water = load_energies("noisey_samples_water.csv", "water_HF")
e_fci_water = reference_energy(water_df, "water_FCI")  # already relative to RHF
water_terms = load_terms("cov_water.csv", :sampler => s -> s .== "sampler_high")

stilbene_df, _ = load_energies("noisey_samples_stilbene.csv", STILBENE * "_HF")
e_fci_stilbene = reference_energy(stilbene_df, STILBENE * "_CAS")
stilbene_terms = load_terms(
    "cov_stilbene.csv", :sampler => s -> s .== STILBENE, :noise => n -> n .== "None",
    :correction => c -> c .== "None", :k => k -> k .== 0.0,
)

fes_df, _ = load_energies("noisey_samples_fe4s4.csv", "fe4s4_HF")
fes_terms = load_terms("cov_fe4s4.csv", :sampler => s -> s .== "simulated_ref")

e_gs_water = e_fci_water  # relative to RHF

build("fig1_hardware.pdf", () -> fig1_hardware(
    water_df, water_terms, stilbene_df, stilbene_terms, fes_df, fes_terms, e_gs_water, e_fci_stilbene,
))
build("fig2_interpolation.pdf", () -> fig2_interpolation(water_terms, e_gs_water))
build("fig3_compilation.pdf", () -> fig3_compilation(
    water_df, water_terms, read_csv("gate_counts.csv"), e_gs_water,
))
build("models.pdf", () -> models(water_df, stilbene_df, fes_df))
build("term_analysis.pdf", () -> term_analysis(water_terms, stilbene_terms, fes_terms))

isempty(SKIPPED) || println("\nSkipped: ", join(SKIPPED, ", "))
