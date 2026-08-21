### A Pluto.jl notebook ###
# v1.0.3

using Markdown
using InteractiveUtils

# ╔═╡ 8a2ba922-6b3e-11f1-b99c-2db0261191ea
begin
	using Makie
	using CairoMakie
	using DataFrames
	using CSV
	using PlutoUI
	using ColorSchemes
	using Statistics
	using LinearAlgebra
	using LaTeXStrings
	WONG = Makie.wong_colors()
	COLORS = colorschemes[:rainbow]
end

# ╔═╡ 38d83e6f-28ba-4f88-b7fa-9714635e0e89
begin
linewidth = 1.0
set_theme!(
    Theme(
        fontsize = 10,
        Axis = (
            # tick marks point into the plot area
            xtickalign = 1,
            ytickalign = 1,
            xticksize = 6,
            yticksize = 6,

            # axis titles left-aligned instead of centered
            titlealign = :left,

            # adjustable line weights, both start at 1.5
            spinewidth = linewidth,   # the axis box/spines
            xtickwidth = linewidth,
            ytickwidth = linewidth,
        ),
        Legend = (
            rowgap=-6,
            colgap=-6,
            famevisible=false,
        ),
        markersize=8
    )
)
end

# ╔═╡ eda2bbb6-bd94-4df1-9fc5-bacb40aecef8
water_df = vcat(
	DataFrame(CSV.File("noisey_samples_SIMULATOR.csv")),
	DataFrame(CSV.File("noisey_samples_MODEL.csv")),
	DataFrame(CSV.File("noisey_samples_FEZ.csv")),
	DataFrame(CSV.File("noisey_samples_FEZ_opt.csv")),
	DataFrame(CSV.File("noisey_samples_DAILY.csv"))
)

# ╔═╡ e11e6a16-95d3-4bc1-abaa-9e4eff7170c4
# Unpack the terms file. Why doesn't this include count data?
begin
	# Start by reading the file and converting to rows
end

# ╔═╡ 8261aee3-5488-4643-b0d8-2685a58ba466
hw = subset(
	water_df,
	:sampler => s -> s .== "hardware",
	:correction => p -> p .== "None"
)

# ╔═╡ 51003ac4-92f2-4569-a359-6ebc2917cfde
dd_df = DataFrame(CSV.File("noisey_samples_DECOUPLING.csv"))

# ╔═╡ 779f60bf-2c8b-431a-a5d4-5b4f6d92c3ec
println(hw.E[1:10])

# ╔═╡ a2dff2c7-2d4e-4b7c-8308-61c2f40ebd9b


# ╔═╡ cbe68b70-a19a-470e-8115-c4fd02cbdce8
println(hw.E_std[1:10])

# ╔═╡ 99808240-5331-42b8-a514-40f9908344c6
# Minimum Shannon Entropies for each unitary rotation (output space complexity)
REF_SHANNON = [4.267787865912867, 4.053160927783864, 4.73345851434416, 4.186579798519559, 4.665530121998394, 3.1550675358456406, 3.7473356668916655, 4.754618690359996, 5.358106015624638, 4.405438244181986, 1.5739766819123406, 6.300134565349657, 2.7519268873523095, 1.5562702337930499, 0.5483413678044492, 6.1417438514328575, 2.859885626021315, 1.172019152052725, 2.924481820626703, 2.0000000003808927, 5.443356040138644, 2.0000000003870966, 3.9084450621280227, 3.5665442754405166, 2.000000000058508, 2.0000000003889147, 2.5105093718963274]

# ╔═╡ 8b4e2c53-ca61-43c3-b896-1cfe6f4b64e4
# Count CZ gates for the rotation compiled for IBM Fez
CZ_COUNTS = [64, 72, 56, 64, 68, 68, 80, 64, 80, 76, 60, 80, 52, 60, 64, 80, 56, 68, 56, 64, 68, 48, 68, 72, 66, 76, 72]

# ╔═╡ 38be924a-dd22-458b-bb44-53941ab8012d
ONE_NORM = [156.07339000241294, 45.030477825685495, 27.68789053055435, 5.225056120021638, 1.4437170347388788, 1.5292812427210571, 4.5172848555122185, 1.1385696012614874, 1.9759298737971671, 2.158382631822242, 0.3870487089475127, 1.065417525220322, 0.3862017947785898, 0.5457064873644418, 0.15427797166285143, 0.2643832875692539, 0.2560427107043561, 0.10895835029824376, 0.1579609156108839, 0.04945705161052409, 0.1136350298734907, 0.03888193995783801, 0.04021026470804659, 0.026440754243160343, 0.007942718203043741, 0.001123944462500836, 0.0001235003123062784]

# ╔═╡ fbe81a47-b4a6-4300-b2ba-c11b31a16d2c
# Guessing game results (1 -> 0, 0 -> 1, sum(avg_occs^2))
guessing_game_water = [[0.72655602 0.47920777 8.12155073]
        [0.72417571 0.34317732 8.01089632]
        [0.67617369 0.4027127  7.93591119]
        [0.7223144  0.3515165  7.99397614]
        [0.6916147  0.3551425  7.91637821]
        [0.8190251  0.62488575 8.78143829]
        [0.8243866  0.6420325  8.70454196]
        [0.6793237  0.46789425 7.99164926]
        [0.6612682  0.3925375  7.89746185]
        [0.710482   0.339985   7.94912415]
        [0.9111537  0.8815055  9.44814366]
        [0.594788   0.29130675 7.64662309]
        [0.8216176  0.73023475 8.87493927]
        [0.9109485  0.86626825 9.39313156]
        [0.9767239  0.97038025 9.85024718]
        [0.6361973  0.30925925 7.72569848]
        [0.8377961  0.6241325  8.81632316]
        [0.9480513  0.9306255  9.67223898]
        [0.8107061  0.76083175 8.94603039]
        [0.8924534  0.63498875 9.        ]
        [0.6087276  0.46398625 7.82099506]
        [0.892543   0.625221   9.        ]
        [0.7318717  0.37409075 8.06278694]
        [0.788042   0.50455375 8.33874648]
        [0.8929105  0.629728   9.        ]
        [0.8946116  0.63381675 9.        ]
        [0.8676153  0.60696275 8.85738538]]

# ╔═╡ 3ae25c95-e189-403e-8ebf-0c5bc5dd1cff
begin
	FeS_df = vcat(
		DataFrame(CSV.File("noisey_samples_Fe4S4_hardware.csv")),
	)
	# if isfile("noisey_samples_Fe4S4_fixed.csv")
	# 	subset!(
	# 		FeS_df,
	# 		:correction => n -> n .!= "recovery"
	# 	)
	# 	FeS_df = FeS_df[.!((FeS_df.correction .== "None") .& (FeS_df.noise .== "readout")), :]
	# 	FeS_df = vcat(
	# 		FeS_df,
	# 		DataFrame(CSV.File("noisey_samples_Fe4S4_fixed.csv")),
	# 	)
	# end
	FeS_df
end

# ╔═╡ 61ef5ff5-d78e-46e5-811e-c7452928d90a
begin
	function extract_terms(terms_file)
		FeS_terms = DataFrame(CSV.File(terms_file))
		ts = [parse(Int64, n[2:end]) for n in names(FeS_terms) if occursin(r"t\d+$", n)]
		sort!(ts)
		nrow(FeS_terms)
		_nterms = length(ts)
		_nrows = _nterms * nrow(FeS_terms)
		
		
		sampler = fill("", _nrows)
		noise = fill("", _nrows)
		correction = fill("", _nrows)
		rots = zeros(Int64, _nrows)
		k_vals = zeros(_nrows)
		t_vals = zeros(_nrows)
		t_std = zeros(_nrows)
		
	
		for (i, row) in enumerate(eachrow(FeS_terms))
			for t in ts
				idx = _nterms * (i - 1) + t
				sampler[idx] = row.sampler
				noise[idx] = row.noise
				correction[idx] = row.correction
				rots[idx] = t
				k_vals[idx] = row.k
				t_vals[idx] = row["t$t"]
				t_std[idx] = row["t$(t)_std"]
			end
		end
		df = DataFrame((sampler=sampler, noise=noise, correction=correction, k=k_vals, rot=rots, t=t_vals, t_std=t_std))
		df.t[df.rot .> 1] .= df.t[df.rot .> 1] ./ 2
		df
	end
	function offset_to_ref(df, filters...)
		reference_df = subset(df, filters...)
		select!(reference_df, :rot, :t => :t_ref, :t_std => :t_std_ref)

		if maximum(df.rot) != nrow(reference_df)
			error("Reference criteria returned multiple rows")
		end
		df = leftjoin(df, reference_df, on=[:rot])
		df[!, :dt] .= df.t .- df.t_ref
		# TODO Handle uncertainty correctly
		df
	end
	FeS_terms = offset_to_ref(
		extract_terms("terms_Fe4S4_hardware.csv"),
		:sampler =>  s -> s .== "simulated_ref"
	)
	  stilbene_terms = offset_to_ref(
		extract_terms("terms_stilbene_EF_HARDWARE.csv"),
		:sampler =>  s -> s .== "sing_090_1414",
		:noise => n -> n .== "None",
		:correction => c -> c .== "None",
		:k => k -> k .== 0.0
	)
	water_terms = offset_to_ref(
		extract_terms("terms_SIMULATOR_COV.csv"),
		:sampler =>  s -> s .== "sampler_high"
	)
end

# ╔═╡ d492fef5-406f-41b0-8f7f-4893a81fdb32
begin
	_d = subset(
		FeS_terms,
		:sampler => s -> s .== "simulated",
		:noise => n -> n .== "readout",
		# :k => k -> isapprox.(k, Ref(.1)),
		:correction => c -> c .== "recovery",
		:rot => r -> r .== 4,
	)
	_d_fig = Figure()
	_d_ax = Axis(_d_fig[1,1])
	scatterlines!(_d_ax, _d.k, _d.dt)
	errorbars!(_d_ax, _d.k, _d.dt, _d.t_std_ref)
	_d_fig
end

# ╔═╡ 605319b6-8246-4ff2-9d11-7067dec39438
FeS_terms

# ╔═╡ 82bbab99-3fc2-4413-9c6f-41cc0daa0fc8
begin
	function plot_guessing_game()
		fig = Figure(size = (4 * 72, 4 * 72))
		ax = Axis(fig[1,1])
		ax.ylabel = L"P_{success}"
		ax.xlabel = L"\Sigma n_i^2"
		scatter!(ax, guessing_game_water[:, 3], guessing_game_water[:, 1], label="1 → 0")
		scatter!(ax, guessing_game_water[:, 3], guessing_game_water[:, 2], label="0 → 1", marker=:utriangle)
		axislegend(ax, valign=:bottom, halign=:right, padding=[0,10,0,0])
		fig
	end
	plot_guessing_game()
end

# ╔═╡ be3121d4-f4f9-4fbd-9929-85d4c6e0f802
vcat([1,2], [1,2])

# ╔═╡ 09378bc1-2f2c-4b1c-bd84-c4de3a3e583a
begin
	df_stilbene = vcat(
		DataFrame(CSV.File("noisey_samples_stilbene.csv")),
	)
	if isfile("noisey_samples_stilbene_fixed.csv")
		subset!(
			df_stilbene,
			:correction => n -> n .!= "recovery"
		)
		df_stilbene = df_stilbene[.!((df_stilbene.correction .== "None") .& (df_stilbene.noise .== "readout")), :]
		df_stilbene = vcat(
			df_stilbene,
			DataFrame(CSV.File("noisey_samples_stilbene_fixed.csv")),
		)
	end
	df_stilbene
end

# ╔═╡ 6c07661f-6879-4f29-a581-3f010af92a8d
begin
	new_stilbene = vcat(
		# DataFrame(CSV.File("noisey_samples_stilbene_EF_exact.csv")),
		DataFrame(CSV.File("noisey_samples_stilbene_EF_HARDWARE.csv")),
		# DataFrame(CSV.File("noisey_samples_stilbene_CAS.csv")),
	)
	# subset!(new_stilbene, :correction => c -> c .!= "postselect")
	# new_stilbene = vcat(
	# 	new_stilbene,
	# 	DataFrame(CSV.File("noisey_samples_stilbene_post_DELETE.csv"))
	# )
end

# ╔═╡ 1eeb4bc8-063b-475d-8584-91a86886b9da
water_ref_vals = Dict(
	"HF" => -74.9631463874886,
	"FCI" => -75.012778,
	"random" => -46.42290485895673,
	"valid" => -61.07135600088302
)

# ╔═╡ 86f0e5fd-d5d4-426f-9693-b738458728da
begin
C_VALID = WONG[1]
C_RANDOM = WONG[2]
C_POSTSELECT = WONG[3]
C_RECOVERY = WONG[4]
C_EXTRA = WONG[5]
end

# ╔═╡ 9a698e64-a8af-4d03-895c-5ac75ebd8af0
begin
	function plot_terms(
		F::GridPosition,
		df_hardware;
		limit=25,
		title=nothing
	)
		ax = Axis(
			F,
			xlabel="rotation",
			ylabel="ΔE"
		)
		if !isnothing(title)
			ax.title = title
		end

		t = []
		rot = []
		grp = zeros(Int64, 0)
		labels = []
		colors = []

		# Plot raw data
		# df = subset(
		# 	df_hardware,
		# 	:correction => c -> c .== "None",
		# 	:rot => r -> r .<= limit
		# )
		# t = vcat(t, df.dt)
		# rot = vcat(rot, df.rot)
		# grp = vcat(grp, ones(Int64, length(df.t)) .+ 0)
		# push!(labels, "raw")
		# colors = vcat(colors, fill(C_RANDOM, nrow(df)))

		# Plot postselect data
		df = subset(
			df_hardware,
			:correction => c -> c .== "postselect",
			:rot => r -> r .<= limit
		)
		t = vcat(t, df.dt)
		rot = vcat(rot, df.rot)
		grp = vcat(grp, ones(Int64, length(df.t)) .+ 1)
		push!(labels, "postselect")
		colors = vcat(colors, fill(C_POSTSELECT, nrow(df)))

		# Plot recovery data
		df = subset(
			df_hardware,
			:correction => c -> c .== "recovery",
			:rot => r -> r .<= limit
		)
		t = vcat(t, df.dt)
		rot = vcat(rot, df.rot)
		grp = vcat(grp, ones(Int64, length(df.t)) .+ 2)
		push!(labels, "recovery")
		colors = vcat(colors, fill(C_RECOVERY, nrow(df)))

		barplot!(
			ax,
			rot .- 1,
			t,
			dodge=grp,
			color=colors,
			label=labels
		)
		# axislegend(ax, orientation=:horizontal, colgap=12)
		ax
	end
	function plot_terms(
		df_hardware;
		limit=25,
		title=nothing
	)
		fig = Figure()
		F = fig[1,1]
		ax = plot_terms(F, df_hardware; limit, title)
		return fig
	end
end

# ╔═╡ 873ffbb0-ebe7-44b1-a45f-4ed11c935f41
plot_terms(
	subset(
		water_terms,
		:sampler => s -> s .== "hardware_agg",
		:noise => n -> n .== "None",
	),
	title="water"
)

# ╔═╡ 2b8b6d29-7d5c-488e-975d-d36001e2717c
plot_terms(
	subset(
		stilbene_terms,
		:noise => s -> s .== "sing_090_1414_hardware_n1000000",
	),
	title="stilbene"
)

# ╔═╡ 63c3629d-7d64-43ae-99c8-85e7eacb70d2
plot_terms(
	subset(
		water_terms,
		:sampler => s -> s .== "simulated",
		:noise => n -> n .== "readout",
		:k => k -> isapprox.(k, Ref(.1))
	),
	title="water"
)

# ╔═╡ d95bc6cb-a555-4572-9f10-8c67172c8b49
plot_terms(
	subset(
		stilbene_terms,
		:sampler => s -> s .== "sing_090_1414",
		:noise => n -> n .== "readout",
		:k => k -> isapprox.(k, Ref(.1))
	),
	title="stilbene"
)

# ╔═╡ dc6bdc8a-4414-485c-b3ca-9291c26381a3
plot_terms(
	subset(
		FeS_terms,
		:sampler => s -> s .== "simulated",
		:noise => n -> n .== "readout",
		:k => k -> isapprox.(k, Ref(.1))
	),
	title="[4Fe4S]"
)

# ╔═╡ 34d4b78d-6ab3-4f52-b45e-89f9e8d9928e
begin
	fig_errors = Figure(size=(3.5 * 72, 6 * 72))
	tw_ax = plot_terms(
		fig_errors[1,1],
		subset(
			water_terms,
			:sampler => s -> s .== "hardware_agg",
			:noise => n -> n .== "None",
		),
		title="a) water",
		limit=10
	)
	tstil_ax = plot_terms(
		fig_errors[2,1],
		subset(
			stilbene_terms,
			:noise => s -> s .== "sing_090_1414_hardware_n1000000",
		),
		title="b) stilbene",
		limit=10
	)
	tfes_ax = plot_terms(
		fig_errors[3,1],
		subset(
			FeS_terms,
			:sampler => s -> s .== "hardware",
			:noise => n -> n .== "fe4s4_ibm_boston_hardware_n4000000",
		),
		title="c) [4Fe4S]",
		limit=10
	)
	tfes_ax.xticks = tstil_ax.xticks = tw_ax.xticks = 0:10
	tstil_ax.xticklabelsvisible = tw_ax.xticklabelsvisible = false
	tstil_ax.xlabelvisible = tw_ax.xlabelvisible = false
	rowgap!(fig_errors.layout, 6)
	Legend(fig_errors[4,1], tfes_ax, tellheight=true, tellwidth=false, orientation=:horizontal, colgap=12, margin=[0,0,0,0], framevisible=false)
	fig_errors
end

# ╔═╡ 58a9d943-81bf-4a3c-b62c-93f0522174d2
begin
	docc = DataFrame(CSV.File("avg_occs_SIMULATOR.csv"))
	docc[!, :occs] = [[r[Symbol(i)] for i in 1:14] for r in eachrow(docc)];
end

# ╔═╡ 2ccff24e-c904-474e-bc95-3bbf13a5bd4f
begin
	docc_stilbene = DataFrame(CSV.File("avg_occs_stilbene_EF_HARDWARE.csv"))
	docc_stilbene[!, :occs] = [[r[Symbol(i)] for i in 1:28] for r in eachrow(docc_stilbene)];
end

# ╔═╡ c84e0b6b-c20e-46d0-9f31-53e9f15ad9e4
begin
	docc_FeS = DataFrame(CSV.File("avg_occs_Fe4S4.csv"))
	
	if isfile("avg_occs_Fe4S4_fixed.csv")
		subset!(
			docc_FeS,
			:correction => n -> n .!= "recovery"
		)
		docc_FeS = docc_FeS[.!((docc_FeS.correction .== "None") .& (docc_FeS.noise .== "readout")), :]
		docc_FeS = vcat(
			docc_FeS,
			DataFrame(CSV.File("avg_occs_Fe4S4_fixed.csv")),
		)
	end
	docc_FeS[!, :occs] = [[r[Symbol(i)] for i in 1:28] for r in eachrow(docc_FeS)];
end

# ╔═╡ 14d69bec-6dc0-454e-8909-d7d858e3d92b
function plot_error!(ax, _d, color; label=nothing, marker=:circle)
	sort!(_d, [:k])
	scatterlines!(ax, _d.k, _d.E, label=label, color=color, marker=marker)
	errorbars!(ax, _d.k, _d.E, _d.E_std, whiskerwidth=8, color=color)
end

# ╔═╡ 41c3c9be-bc69-44b4-930d-c7e3fe1bea8e
function plot_energies!(ax, df; sampler="simulated", noise="readout")
		_d = subset(
			df,
			:sampler => s -> s .== sampler,
			:noise => s -> s .== "valid",
			# :correction => c -> c .== "None",
			:correction => c -> in.(c, Ref(["postselect", "None"])),
		)
		# plot_error!(ax, _d, C_VALID; label="valid random")
		sort!(_d, [:k])
		lines!(ax, _d.k, _d.E; label="valid random", color=:grey, linestyle=:dash)

		# _d = subset(
		# 	df,
		# 	:sampler => s -> s .== sampler,
		# 	:noise => s -> s .== noise,
		# 	:correction => c -> c .== "None",
		# )
		# plot_error!(ax, _d, C_RANDOM; label="random", marker=:utriangle)

		_d = subset(
			df,
			:sampler => s -> s .== sampler,
			:noise => s -> s .== noise,
			:correction => c -> c .== "postselect",
		)
		# println(_d)
		plot_error!(ax, _d, C_POSTSELECT; label="postselect", marker=:rect)

		_d = subset(
			df,
			:sampler => s -> s .== sampler,
			:noise => s -> s .== noise,
			:correction => c -> c .== "recovery",
		)
		plot_error!(ax, _d, C_RECOVERY; label="recovery", marker=:diamond)
		
		# _d = subset(
		# 	df,
		# 	:sampler => s -> s .== sampler,
		# 	:noise => s -> s .== noise,
		# 	# :correction => c -> c .== "extraferm_-4",
		# 	:correction => c -> c .== "extraferm_-7"
		# )
		# # plot_error!(ax, _d, C_EXTRA; label="ExtraFerm (τ=-4)", marker=:diamond)
		#   plot_error!(ax, _d, C_EXTRA; label="ExtraFerm (τ=-7)", marker=:diamond)
end

# ╔═╡ efcab66c-22f1-460f-9919-e8339867f06b
begin
	function daily_plot()
		d = subset(
			water_df, 
			:sampler => s -> startswith.(s, Ref("daily_")),
			:correction => p -> p .== "postselect",
			# :correction => p -> p .== "None"
		)
		fig = Figure()
		ax = Axis(fig[1,1])
		scatter!(ax, [1, 2, 3], d.E),
		errorbars!(ax, [1, 2, 3], d.E, d.E_std)
		hlines!(ax, water_ref_vals["FCI"], linestyle=:dash, color=:red)
		fig
	end
	daily_plot()
end

# ╔═╡ 429ae21c-d85e-4c7a-a3d5-90aebc89865c
subset(
	new_stilbene,
	:sampler => s -> endswith.(s, Ref("_HF"))
)

# ╔═╡ 7098c7b1-6b88-42a1-8415-4ab51a771250
begin
	function plot_stilbene_()
		SAMPLER = "sing_090_1010"
		# SAMPLER = "sing_180_1010"
		# SAMPLER = "sing_090_1414"
		# SAMPLER = "sing_180_1414"
		# SAMPLER = "trip_090_1010"
		# SAMPLER = "trip_180_1010"
		# SAMPLER = "trip_090_1414"
		# SAMPLER = "trip_180_1414"
		fig = Figure(size=(72 * 7, 72 * 4))

		# Plot stilbene
		ax_stilbene = Axis(
			fig[1,1],
			title = "a) stilbene (10e,10o)",
			titlealign = :left,
			xlabel = L"$k$",
			ylabel = "E (Eh)"
		)
		ax_stilbene_new = Axis(
			fig[1,2],
			title = "b) stilbene (10e,10o)",
			titlealign = :left,
			xlabel = L"$k$",
			ylabel = "E (Eh)"
		)
		linkyaxes!(ax_stilbene, ax_stilbene_new)

		ref_energy = subset(
			new_stilbene,
			:sampler => s -> s .== SAMPLER * "_HF"
		).E[1]
		
		# hlines!(ax_stilbene, water_ref_vals["FCI"], label="FCI", linestyle=:dash)
		# hlines!(ax_stilbene, water_ref_vals["random"], label="random", linestyle=:dash)
		# hlines!(ax_stilbene, water_ref_vals["valid"], label="valid noise", linestyle=:dash)

		
		hlines!(ax_stilbene, ref_energy, label="HF", linestyle=:dash)
		plot_energies!(ax_stilbene, df_stilbene; sampler=SAMPLER, noise="random")

		hlines!(ax_stilbene_new, ref_energy, label="HF", linestyle=:dash)
		plot_energies!(ax_stilbene_new, new_stilbene; sampler=SAMPLER, noise="readout")
		
		Legend(
			fig[2,1:2], [ax_stilbene, ax_stilbene_new],
			orientation = :horizontal,
			merge = true,
			tellheight = true,
			# tellwidth = true,
			nbanks=2,
			margin=(0, 0, 0, 0),
			rowgap=-6
		)
		
		fig
		# subset(
		# 	new_stilbene,
		# 	:sampler => s -> s .== "simulated",
		# 	:noise => s -> s .== "readout",
		# 	:correction => c -> c .== "postselect",
		# )
	end
	plot_stilbene_()
end

# ╔═╡ 557f235d-b38e-42f0-8a0b-edb579107c2c
begin
	function extraferm_stilbene_plot()
		fig = Figure(size=(72 * 7, 72 * 4))

		# Plot water!
		ax = Axis(
			fig[1,1],
			title = "a) energy",
			titlealign = :left,
			xlabel = L"$k$",
			ylabel = "E (Eh)"
		)
		ax_samples = Axis(
			fig[1, 2],
			title = "b) samples",
			titlealign = :left,
			xlabel = L"$k$",
			ylabel = "# samples"
		)

		hlines!(ax, -536.7997792221162, label="HF", linestyle=:dash)

		_d = subset(
			new_stilbene,
			:sampler => s -> s .== "sing_090_1414",
			:noise => s -> s .== "readout",
			:correction => c -> c .== "recovery",
		)
		plot_error!(ax, _d, C_RECOVERY; label="recovery", marker=:diamond)
		hlines!(ax_samples, 1.00822e6, label="recovery", color=C_RECOVERY)

		_d = subset(
			new_stilbene,
			:sampler => s -> s .== "sing_090_1414",
			:noise => s -> s .== "readout",
			:correction => c -> c .== "extraferm_replace",
		)
		plot_error!(ax, _d, :red; label="replace", marker=:circle)

		# Plot the extraferm data
		NOISE_MODEL = "readout"
		d = subset(
			new_stilbene,
			:correction => c -> startswith.(c, Ref("extraferm_")),
			:noise => n -> n .== NOISE_MODEL,
			:sampler => n -> n .== "sing_090_1414"
		)

		threshes = [-4, -5, -6, -7, -8, -9, -10, -11]

		for thresh in threshes
			_c = (-thresh + maximum(threshes)) / length(threshes)
			_d = subset(d,
				:correction => c -> startswith.(c, Ref("extraferm_$thresh"))
			)
			scatterlines!(ax, _d.k, _d.E, label=L"\tau=%$thresh", color=COLORS[_c])
			errorbars!(ax, _d.k, _d.E, _d.E_std, whiskerwidth=8, color=COLORS[_c])
			scatterlines!(ax_samples, _d.k, _d.actual_samples, label=label=L"\tau=%$thresh", color=COLORS[_c])
		end

		# Plot the extraferm data
		NOISE_MODEL = "readout"
		d = subset(
			new_stilbene,
			:correction => c -> startswith.(c, Ref("extraferm_")),
			:noise => n -> n .== NOISE_MODEL,
			:sampler => n -> n .== "sing_090_1414"
		)

		Legend(
			fig[2,1:2], [ax, ax_samples],
			orientation = :horizontal,
			merge = true,
			tellheight = true,
			# tellwidth = true,
			nbanks=2,
			margin=(0, 0, 0, 0),
			rowgap=-6
		)
		save("figures/extraferm.pdf", fig)
		fig
	end

	extraferm_stilbene_plot()
end

# ╔═╡ 219a81d7-e658-43c2-a556-ac63651bf593
function plot_water(F::GridPosition; title=nothing)
	ax = Axis(F, title = "a) water (10e,7o)",
		#titlealign = :left,
		xlabel = L"$k$",
		ylabel = "E (Eh)"
	)
	if !isnothing(title)
		ax.title = title
	end
	hlines!(ax, water_ref_vals["HF"], label="HF", linestyle=:dash)
	hlines!(ax, water_ref_vals["FCI"], label="FCI", linestyle=:dash)
	# hlines!(ax_water, water_ref_vals["FCI"], label="FCI", linestyle=:dash)
	# hlines!(ax, water_ref_vals["random"], label="random", linestyle=:dash)
	# hlines!(ax, water_ref_vals["valid"], label="valid noise",linestyle=:dash)
	plot_energies!(ax, water_df; sampler="simulated")
	ax
end

# ╔═╡ 356fcb47-1da3-4de9-aed3-fecefb284683
function plot_stilbene(F::GridPosition; SAMPLER="sing_090_1010", title=nothing)
	ax = Axis(
		F,
		titlealign = :left,
		xlabel = L"$k$",
		ylabel = "E (Eh)"
	)
	if !isnothing(title)
		ax.title = title
	end
	ref_energy = subset(
		new_stilbene,
		:sampler => s -> s .== SAMPLER * "_HF"
	).E[1]
	ref_FCI_energy = subset(
		new_stilbene,
		:sampler => s -> s .== SAMPLER * "_CAS"
	).E[1]
	
	hlines!(ax, ref_energy, label="HF", linestyle=:dash)
	hlines!(ax, ref_FCI_energy, label="FCI", linestyle=:dash)
	# plot_energies!(ax, df_stilbene; sampler=SAMPLER, noise="random")
	plot_energies!(ax, new_stilbene; sampler=SAMPLER, noise="readout")
	ax
end

# ╔═╡ 6bdf23e4-35d6-4023-bdb8-c013f86286f1
function plot_FeS(F::GridPosition)
	ax = Axis(
		F,
		title = "c) [4Fe4S] (54e,36o)",
		xlabel = L"$k$",
		ylabel = "E (Eh)"
	)
	hlines!(ax, -326.54741547557, label="HF", linestyle=:dash)
	plot_energies!(ax, FeS_df; sampler="simulated", noise="readout")
end

# ╔═╡ a956d5f8-d1af-4ce5-992a-a81dc2f89b19
function plot_hardware(
	F::GridPosition;
	denergy=water_df,
	title=nothing,
	SAMPLER="hardware_agg",
	NOISE="None",
	HF_ref=water_ref_vals["HF"],
	FCI_ref=water_ref_vals["FCI"],
)
	labels = [
		("raw", "None")
		("postselect", "postselect")
		("recovery", "recovery")
		# (L"\tau = -2", "extraferm_-2")
		# (L"\tau = -3", "extraferm_-3")
		# (L"\tau = -4", "extraferm_-4")
		# (L"\tau = -5", "extraferm_-5")
		# (L"\tau = -6", "extraferm_-6")
	]
	colors = [
		C_RANDOM, C_POSTSELECT, C_RECOVERY,
		COLORS[0/4],
		COLORS[1/4],
		COLORS[2/4],
		COLORS[3/4],
		COLORS[4/4],
	]
	ax = Axis(
		F,
		xticks=(1:length(labels), [l[1] for l in labels]),
		xticklabelrotation=pi/4,
		ylabel="E (Eh)",
	)
	if !isnothing(title)
		ax.title = title
	end

	if !isnothing(HF_ref)
		hf = hlines!(ax, HF_ref, label="HF", linestyle=:dash)
	end
	if !isnothing(FCI_ref)
		fci = hlines!(ax, FCI_ref, label="FCI", linestyle=:dash)
	end
	
	for (i, (l, k)) in enumerate(labels)
		df = subset(
			denergy,
			:sampler => s -> s .== SAMPLER,
			:noise => n -> n .== NOISE,
			:correction => c -> c .== k,
		)
		scatter!(ax, [i], [df.E[1]], label=l, color=colors[i])
		errorbars!(
			ax, [i], [df.E[1]], [df.E_std[1]], whiskerwidth=8, color=colors[i]
		)
	end
	ax
end

# ╔═╡ 4ba0fc8f-efae-4be2-8fca-29cda4a780af
subset(FeS_df,
	   :sampler => s -> s .== "hardware",
	   :noise => n -> n .== "fe4s4_ibm_boston_hardware_n4000000",
	   :correction => c -> c .== "recovery",
)

# ╔═╡ e5e544c3-e775-4ea5-9055-691789c805e0
unique(FeS_df.sampler)

# ╔═╡ ef0d6913-ab8a-4d80-81ac-1f8bc396752c
function plot_sim_error(F::GridPosition; title=nothing)
	LABELS = Dict(
		"sim_dep" => "dep.",
		"sim_amp" => "amp. damp.",
		"sim_read" => "readout"
	)
	MARKERS = [:circle, :rect, :utriangle]
	XLABEl = "XX reps."
	ax = Axis(
		F,
		ylabel="E (Eh)",
		title="a) energy",
		titlealign=:left
	)
	if !isnothing(title)
		ax.title = title
	end

	# Plot the reference values
	hf = hlines!(ax, water_ref_vals["HF"], label="HF", linestyle=:dash)
	fci = hlines!(ax, water_ref_vals["FCI"], label="FCI", linestyle=:dash)

	sim_dat = subset(
		water_df,
		:noise => n -> startswith.(n, Ref("sim")),
		:correction => c -> c .== "postselect",
		:k => k -> k .<= 0.075
	)

	for (i, nm) in enumerate(["sim_dep", "sim_read"])
		d = subset(sim_dat, :noise => n -> n .== nm)
		sort!(d, [:k])
		scatterlines!(ax, d.k, d.E, label=LABELS[nm], marker=MARKERS[i])
		errorbars!(ax, d.k, d.E, d.E_std, whiskerwidth=8)
	end
	ax
end

# ╔═╡ ee588f57-81d2-4b14-9377-c10017fdb351
function plot_hw_error(F::GridPosition; title=nothing)
	COMPUTER = "fez"
	
	LABELS = Dict(
		"None" => "raw",
		"postselect" => "postselect",
		"recovery" => "recovery",
		"boston" => "Boston",
		"fez" => "Fez"
	)
	COLORS = Dict(
		"None" => C_RANDOM,
		"postselect" => C_POSTSELECT,
		"recovery" => C_RECOVERY,
		"boston" => C_RANDOM,
		"fez" => C_POSTSELECT
	)
	MARKERS = [:circle, :rect, :utriangle]

	XLABEL = "XX reps."
	fig = Figure(
		size = (72 * 3.5, 72 * 7.5)
	)
	ax = Axis(
		F,
		ylabel="E (Eh)",
		title="a) energy",
		xlabel=XLABEL,
	)
	if !isnothing(title)
		ax.title = title
	end

	# Plot the reference values
	hf = hlines!(ax, water_ref_vals["HF"], label="HF", linestyle=:dash)
	fci = hlines!(ax, water_ref_vals["FCI"], label="FCI", linestyle=:dash)
	
	sim_dat = subset(
		dd_df,
		:noise => n -> n .== COMPUTER,
	)

	for (i, nm) in enumerate(["boston", "fez"])
		d = subset(
			dd_df,
			:noise => n -> n .== nm,
			:correction => n -> n .== "postselect"
		)
		sort!(d, [:k])
		scatterlines!(ax, d.k, d.E, label=LABELS[nm], marker=MARKERS[i], color=COLORS[nm])
		errorbars!(ax, d.k, d.E, d.E_std, whiskerwidth=8, color=COLORS[nm])
	end
	ax
end

# ╔═╡ b746eff1-326c-4c13-8a04-d707a9ba1fd3
function plot_extraferm(F::GridPosition; title=nothing)
	ax = Axis(
		F,
		title = "a) energy",
		titlealign = :left,
		xlabel = L"$k$",
		ylabel = "E (Eh)"
	)
	if !isnothing(title)
		ax.title = title
	end

	hlines!(ax, water_ref_vals["HF"], label="HF", linestyle=:dash)
	hlines!(ax, water_ref_vals["FCI"], label="FCI", linestyle=:dash)

	_d = subset(
		water_df,
		:sampler => s -> s .== "simulated",
		:noise => s -> s .== "readout",
		:correction => c -> c .== "recovery",
	)
	plot_error!(ax, _d, C_RECOVERY; label="recovery", marker=:diamond)

	# Plot the extraferm data
	NOISE_MODEL = "readout"
	d = subset(
		water_df,
		:correction => c -> startswith.(c, Ref("extraferm_")),
		:noise => n -> n .== NOISE_MODEL,
		:sampler => n -> n .== "simulated"
	)
	
	threshes = [-2, -3, -4, -5, -6, -7, -8, -9, -10, -11, -12]
	for thresh in threshes
		_c = (maximum(threshes) - thresh) / (maximum(threshes) - minimum(threshes))
		_c = 1.0 - _c
		_d = subset(d,
			:correction => c -> startswith.(c, Ref("extraferm_$thresh"))
		)
		#scatterlines!(ax, _d.k, _d.E, label=L"\tau=%$thresh", color=COLORS[_c])
		scatterlines!(ax, _d.k, _d.E, label=L"\tau=%$thresh", color=COLORS[_c], markersize=4)
		#errorbars!(ax, _d.k, _d.E, _d.E_std, whiskerwidth=8, color=COLORS[_c])
	end

	# Legend(
	# 	fig[2,1:2], [ax, ax_samples],
	# 	orientation = :horizontal,
	# 	merge = true,
	# 	tellheight = true,
	# 	# tellwidth = true,
	# 	nbanks=2,
	# 	margin=(0, 0, 0, 0),
	# 	rowgap=-6
	# )
	ax
end

# ╔═╡ d1cf33c0-bff1-4a97-b178-61316b852526
subset(
	new_stilbene,
	:sampler => s -> s .== "sing_090_1010",
	:correction => c -> c .== "extraferm_replace" 
)

# ╔═╡ a7bd5d99-f3b4-468e-9a98-4d948b1fe161
function plot_extraferm_stilbene(
	F::GridPosition;
	SAMPLER="sing_090_1010",
	title=nothing,
	NOISE_MODEL="readout"
)
	ax = Axis(
		F,
		titlealign = :left,
		xlabel = L"$k$",
		ylabel = "E (Eh)"
	)
	if !isnothing(title)
		ax.title = title
	end
	ref_energy = subset(
		new_stilbene,
		:sampler => s -> s .== SAMPLER * "_HF"
	).E[1]
	ref_FCI_energy = subset(
		new_stilbene,
		:sampler => s -> s .== SAMPLER * "_CAS"
	).E[1]

	hlines!(ax, ref_energy, label="HF", linestyle=:dash)
	hlines!(ax, ref_FCI_energy, label="FCI", linestyle=:dash)

	_d = subset(
		new_stilbene,
		:sampler => s -> s .== SAMPLER,
		:noise => s -> s .== "readout",
		:correction => c -> c .== "recovery",
	)
	plot_error!(ax, _d, C_RECOVERY; label="recovery", marker=:diamond)

	# Plot the extraferm data
	d = subset(
		new_stilbene,
		:sampler => n -> n .== SAMPLER,
		:correction => c -> startswith.(c, Ref("extraferm_")),
		:noise => n -> n .== NOISE_MODEL,
	)

	threshes = [-2, -3, -4, -5, -6, -7, -8, -9, -10, -11, -12]
	# threshes = [-2, -4, -6, -8, -10, -12]
	for thresh in threshes
		# _c = (-thresh + maximum(threshes)) / (maximum(threshes) - minimum(threshes))
		_c = (maximum(threshes) - thresh) / (maximum(threshes) - minimum(threshes))
		_c = 1.0 - _c
		_d = subset(d,
			:correction => c -> startswith.(c, Ref("extraferm_$thresh"))
		)
		scatterlines!(
			ax,
			_d.k, _d.E,
			color=COLORS[_c], markersize=6
		)
		# errorbars!(ax, _d.k, _d.E, _d.E_std, whiskerwidth=8, color=COLORS[_c])
	end
	ax
end

# ╔═╡ 973e511f-7b66-4d7c-ab08-d9fbad460a13
begin
	fefs = Figure()
	ax_fefs = plot_extraferm_stilbene(fefs[1,1])
	fefs
end

# ╔═╡ 52ace902-3fbb-4494-9400-5861dcebd233
isapprox.([1,2], [1,3])

# ╔═╡ 743bc4e4-f71d-48ac-ac24-2cb48b23f82f
function filter_occ(d, sampler, k_val, rot, correction="None")
	d_exact = subset(
		d,
		:sampler => s -> s .== sampler,
		:k => k -> isapprox.(k, k_val),
		:rotation => r -> r .== rot,
		:correction => p -> p .== correction
	)
	y = d_exact[1, :occs]
	x = 1:length(y)

	return x, y
end

# ╔═╡ 28e67e7f-b4e0-4223-accc-e4f5a1413341
function plot_occs(
	F::GridPosition;
	docc=docc,
	ROTATION=0,
	SAMPLER="simulated",
	NOISE="readout",
	CORRECTION="recovery",
	xticks=[],
	kvals=nothing,
	title=nothing
)
	ax = Axis(
		F,
		xticks=xticks,
		ylabel="occupancy",
		xlabel="orb. idx."
	)
	if isnothing(title)
		ax.title = "Rotation $(ROTATION): $(CORRECTION)"
	else
		ax.title = title
	end
	ylims!(ax, [0, 1])

	# if SAMPLER == "simulator"
	# 	hlines!(ax_o, 0.5, linestyle=:dash, color=:green, label="occ=1/2")
	# else
	# 	hlines!(ax_o, 5/7, linestyle=:dash, color=:green, label="occ=5/7")
	# end

	# First, plot the exact case
	# x, y = filter_occ(docc, "exact", 0.0, ROTATION)

	# Pre-filter the data
	_d_pre = subset(
		docc,
		:rotation => r -> r .== ROTATION,
		:sampler => s -> s .== SAMPLER,
		:noise => n -> n .== NOISE,
	)

	if isnothing(kvals)
		kvals = sort(unique(_d_pre.k))
	end

	# Plot!
	for k in kvals
		# Plot k=0 as exact
		if isapprox(k, 0.0)
			c = :black
		else
			c = COLORS[k]
		end	
		x, y = filter_occ(_d_pre, SAMPLER, k, ROTATION, CORRECTION)
		norb = Int64(length(x) // 2)
		scatterlines!(ax, x[1:norb], y[1:norb], color=c, label="k=$(round(k, digits=2))")
	end
	# fig_occs[1,2] = Legend(fig_occs, ax_o, framevisible=false)
	ax
end

# ╔═╡ a3b8acea-a326-48f2-9b6e-7df4c3541432
function plot_both_occs(
	F::GridPosition;
	docc=docc,
	ROTATION=0,
	SAMPLER="simulated",
	NOISE="readout",
	xticks=[],
	kvals=nothing,
	title=nothing
)
	gl = GridLayout(F)
	postselect = plot_occs(gl[1,1],
		docc=docc,
		ROTATION=ROTATION,
		SAMPLER=SAMPLER,
		CORRECTION="postselect",
		NOISE=NOISE,
		title=isnothing(title) ? "Rotation $ROTATION" : title,
		xticks=[],
		kvals=kvals,
	)
	text!(postselect, 0, 0, text="POST", align=(:left, :bottom), font=:bold, space=:relative, offset=(5,5))
	postselect.xticklabelsvisible = false
	postselect.xlabelvisible = false
	
	recovery = plot_occs(gl[2,1],
		docc=docc,
		ROTATION=ROTATION,
		SAMPLER=SAMPLER,
		CORRECTION="recovery",
		NOISE=NOISE,
		xticks=[],
		kvals=kvals,
	)
	recovery.titlevisible=false
	text!(recovery, 0, 0, text="REC", align=(:left, :bottom), font=:bold, space=:relative, offset=(5,5))
	
	rowgap!(gl, 0)
	linkyaxes!(postselect, recovery)
	return gl
end

# ╔═╡ 5ce30eb7-49a2-447e-a3cb-cdf0bc1dce01
begin
	fig_occs = Figure()
	# plot_occs(fig_occs[1,1]; docc=docc, CORRECTION="recovery", kvals=[0, 0.4, 0.7, 1.0])
	# plot_occs(fig_occs[1,2]; docc=docc_stilbene, SAMPLER="sing_090_1414", CORRECTION="recovery", kvals=[0, 0.4, 0.7, 1.0])
	plot_both_occs(fig_occs[1,1]; docc=docc, SAMPLER="simulated", kvals=[0.0, 0.4, 0.7, 1.0])
	# Axis(fig_occs[1,2], ylabelvisible=false, yticklabelsvisible=false)
	colgap!(fig_occs.layout, 0)
	fig_occs
end

# ╔═╡ 69cc8347-f7e1-47f9-b039-d19c2880dcd2
d_cov_water = DataFrame(CSV.File("cov_SIMULATOR_COV.csv"))

# ╔═╡ 7a80e57b-b197-4e5b-adc9-bc1dd4a0c075
d_cov_stilbene = DataFrame(CSV.File("cov_stilbene_EF_HARDWARE.csv"))

# ╔═╡ 77604821-46fb-4d33-8b94-c542dfe3084c
d_cov_FeS = DataFrame(CSV.File("cov_Fe4S4_hardware.csv"))

# ╔═╡ 491bd32d-136b-42e7-80e6-d3cd2f7796b9
unique(d_cov_water.noise)

# ╔═╡ 4b79307b-7fd1-45d8-a58b-8d07a1fb7aff
function plot_cov(
	F::GridPosition;
	dcov=d_cov_water,
	rots=[0, 1],
	SAMPLER="simulated",
	NOISE="readout",
	CORRECTION="postselect",
	# xticks=[],
	# kvals=nothing,
	title=nothing
)
	colors = [
		COLORS
	]
	ax = Axis(
		F,
		ylabel="sum(|COV(x_exact) - COV(x)|)",
		xlabel=L"$k$"
	)
	for r in rots
		_d = subset(
			dcov,
			:sampler => s -> s .== SAMPLER,
			:noise => n -> n .== NOISE,
			:correction => c -> c .== "postselect",
			:rot => _r -> _r .== r
		)

		if "nsamples" in names(_d)
			_d.dcorr[_d.nsamples .< 10_000] .= NaN
		end
		
		lines!(ax, _d.k, _d.dcorr, linestyle=:dash, color=WONG[r+1], label="post, R=$r")
	end

	for r in rots
		_d = subset(
			dcov,
			:sampler => s -> s .== SAMPLER,
			:noise => n -> n .== NOISE,
			:correction => c -> c .== "recovery",
			:rot => _r -> _r .== r
		)
		lines!(ax, _d.k, _d.dcorr, linestyle=:solid, color=WONG[r+1], label="rec, R=$r")
	end

	# println("VALID")
	# for r in rots
	# 	_d = subset(
	# 		dcov,
	# 		:sampler => s -> s .== SAMPLER,
	# 		:noise => n -> n .== "valid",
	# 		:correction => c -> c .== "None",
	# 		:rot => _r -> _r .== r
	# 	)
	# 	lines!(ax, _d.k, _d.dcorr, linestyle=:dot, color=WONG[r+1], label="valid, R=$r")
	# end

	if !isnothing(title)
		ax.title = title
	end
	ax
end

# ╔═╡ 33c485b4-19dc-46a8-9314-a9fe8befd541
begin
	fig_cov = Figure()
	# plot_cov(fig_cov[1,1]; dcov=d_cov_stilbene, SAMPLER="sing_090_1414")
	plot_cov(fig_cov[1,1]; dcov=d_cov_FeS)
	fig_cov
end

# ╔═╡ d98ee6e2-5725-4288-ac82-10e5e1bb9975
# ╠═╡ disabled = true
#=╠═╡
begin
	fig = Figure()
	plot_occs(fig[1,1]; CORRECTION="postselect")
	fig
end
  ╠═╡ =#

# ╔═╡ 129753f9-9c62-4583-87a8-d8920e8f3016
# First bank of figures: introduce errors and correction strategies
begin
	function plot_fig1()
		fig = Figure(size=(7.5 * 72, 4 * 72))
		ax_w = plot_water(fig[1,1]; title="a) water (10e,7o)")
		ax_s = plot_stilbene(
			fig[1,2];
			SAMPLER="sing_090_1414",
			title="b) stilbene (14e,14o)"
		)
		ax_f = plot_FeS(fig[1,3])
		Legend(
			fig[2,1:3],
			ax_w,
			tellwidth=false,
			tellheight=true,
			orientation=:horizontal,
			rowgap=-6,
			colgap=12,
			margin=[0,0,0,0],
			padding=[0,0,0,0],
			framevisible=false,
			nbanks=2
		)
		save("figures/models.pdf", fig)
		fig
	end
	plot_fig1()
end

# ╔═╡ b065e3b2-c56a-4841-b6cd-0957cf0c62e8
# First bank of figures: introduce errors and correction strategies
begin
	function plot_fig2()
		fig = Figure(size=(6.5 * 72, 7.0 * 72))
		ax_post = plot_occs(fig[1,1]; CORRECTION="postselect", title="a) postselect; R=0")
		ax_post = plot_occs(fig[1,2]; ROTATION=1, CORRECTION="postselect", title="b) postselect; R=1")
		ax_rec = plot_occs(fig[2,1]; CORRECTION="recovery", title="c) recovery; R=0")
		ax_rec = plot_occs(fig[2,2]; ROTATION=1, CORRECTION="recovery", title="d) recovery; R=1")
		# Legend(fig[1:2, 3], ax_rec, framevisible=true, rowgap=-6)
		Colorbar(
			fig[1:2, 3],
			vertical=true,
			limits=(0, 1),
			colormap=:rainbow,
			label=L"k",
			tellheight=true,
			halign=:left
		)
		ax_ef = plot_extraferm(fig[3,1]; title="e) water PPost")
		ax_ef_stil = plot_extraferm_stilbene(fig[3,2]; title="f) stilbene PPost")
		
		ef_legend = GridLayout(fig[3,3])
		Colorbar(
			#fig[3, 3],
			ef_legend[2,1],
			vertical=true,
			limits=(-12, -2),
			colormap=:rainbow,
			label=L"\tau",
			tellheight=true,
			# tellwidth=true,
			# margin=[0,0,0,0],
			halign=:left
		)
		Legend(
			#fig[4,3],
			ef_legend[1,1],
			ax_ef_stil,
			nbanks=1,
			tellhieght=true,
			# tellwidth=true,
			framevisible=false,
			margin=[0,0,0,0],
			padding=[0,0,0,0],
			halign=:left
		)
		# Legend(
		# 	fig[2,1:3],
		# 	ax_w,
		# 	tellwidth=false,
			# tellheight=true,
		# 	orientation=:horizontal,
		# 	nbanks=2
		# )
		save("figures/corrections.pdf", fig)
		fig
	end
	plot_fig2()
end

# ╔═╡ 49aea5e9-c149-4eef-b5f2-593204a62508
begin
	function plot_fig2_new()
		fig = Figure(size=(7.5 * 72, 7.5 * 72))
		kvals = [0.0, 0.4, 0.7, 1.0]
		
		# WATER
		plot_both_occs(fig[1,1]; docc=docc, ROTATION=0, title="a) Water R=0", kvals=kvals)
		plot_both_occs(fig[1,2]; docc=docc, ROTATION=1, title="b) Water R=1", kvals=kvals)
		ax_cov = plot_cov(fig[1,3]; title="c) Water Cov.")
		# axislegend(ax_cov, valign=:top, halign=:left, framevisible=false, padding=[0,0,0,0])
		ylims!(ax_cov, -0.2, 9.0)

		# STILBENE
		plot_both_occs(fig[2,1]; docc=docc_stilbene, ROTATION=0, SAMPLER="sing_090_1414", title="d) Stilbene R=0", kvals=kvals)
		plot_both_occs(fig[2,2]; docc=docc_stilbene, ROTATION=1, SAMPLER="sing_090_1414", title="e) Stilbene R=1", kvals=kvals)
		plot_cov(fig[2,3]; dcov=d_cov_stilbene, SAMPLER="sing_090_1414", title="f) Stilbene Cov.")
	

		# FeS
		fes_occs_ax = plot_both_occs(fig[3,1]; docc=docc_FeS, ROTATION=0, title="g) [4Fe4S] R=0", kvals=kvals)
		plot_both_occs(fig[3,2]; docc=docc_FeS, ROTATION=1, title="h) [4Fe4S] R=1", kvals=kvals)
		fes_cov_ax = plot_cov(fig[3,3]; dcov=d_cov_FeS, title="i) [4Fe4S] Cov")

		Legend(
			fig[4,1:3],
			[fes_occs_ax.content[1].content, fes_cov_ax],
			orientation=:horizontal,
			nbanks=2,
			colgap=12,
			framevisible=false,
			margine=[0,0,0,0],
			merge=true
		)
		save("figures/occs_new.pdf", fig)
		fig
	end
	plot_fig2_new()
end

# ╔═╡ 5389d91f-630c-464e-8c75-b923710e5689
begin
	function energy_plots()
		fig = Figure(size = (72 * 7.5, 72 * 4))

		# Plot water!
		ax_water = Axis(
			fig[1,1],
			title = "a) water (10e,7o)",
			titlealign = :left,
			xlabel = L"$k$",
			ylabel = "E (Eh)"
		)
		hlines!(ax_water, water_ref_vals["HF"], label="HF", linestyle=:dash)
		# hlines!(ax_water, water_ref_vals["FCI"], label="FCI", linestyle=:dash)
		hlines!(ax_water, water_ref_vals["random"], label="random", linestyle=:dash)
		hlines!(ax_water, water_ref_vals["valid"], label="valid noise", linestyle=:dash)
		plot_energies!(ax_water, water_df; sampler="simulated")

		# Plot stilbene
		ax_stilbene = Axis(
			fig[1,2],
			title = "b) stilbene (14e,14o)",
			titlealign = :left,
			xlabel = L"$k$",
			ylabel = "E (Eh)"
		)
		hlines!(ax_stilbene, -536.8648216926542, label="HF", linestyle=:dash)
		# hlines!(ax_stilbene, water_ref_vals["FCI"], label="FCI", linestyle=:dash)
		# hlines!(ax_stilbene, water_ref_vals["random"], label="random", linestyle=:dash)
		# hlines!(ax_stilbene, water_ref_vals["valid"], label="valid noise", linestyle=:dash)
		plot_energies!(ax_stilbene, df_stilbene; sampler="trip_090_1414", noise="random")

		# Plot 4Fe4S
		ax_FeS = Axis(
			fig[1,3],
			title = "b) [4Fe4S] (54e,36o)",
			titlealign = :left,
			xlabel = L"$k$",
			ylabel = "E (Eh)"
		)
		hlines!(ax_FeS, -326.54741547557, label="HF", linestyle=:dash)
		plot_energies!(ax_FeS, FeS_df; sampler="simulated", noise="readout")
		Legend(
			fig[2, 1:3],
			ax_water,
			orientation=:horizontal,
			nbanks=2,
			margin=(0, 0, 0, 0),
			rowgap=-6)
		save("figures/energy.pdf", fig)
		fig
	end
	energy_plots()
end

# ╔═╡ 9e8515c8-fffd-4e4c-a95f-d77316819f43
begin
	function extraferm_plot_()
		fig = Figure(size = (72 * 7, 72 * 4))

		# Plot water!
		ax = Axis(
			fig[1,1],
			title = "a) energy",
			titlealign = :left,
			xlabel = L"$k$",
			ylabel = "E (Eh)"
		)
		ax_samples = Axis(
			fig[1, 2],
			title = "b) samples",
			titlealign = :left,
			xlabel = L"$k$",
			ylabel = "# samples"
		)

		hlines!(ax, water_ref_vals["HF"], label="HF", linestyle=:dash)

		_d = subset(
			water_df,
			:sampler => s -> s .== "simulated",
			:noise => s -> s .== "readout",
			:correction => c -> c .== "recovery",
		)
		plot_error!(ax, _d, C_RECOVERY; label="recovery", marker=:diamond)
		hlines!(ax_samples, 1.00822e6, label="recovery", color=C_RECOVERY)

		# Plot the extraferm data
		NOISE_MODEL = "readout"
		d = subset(
			water_df,
			:correction => c -> startswith.(c, Ref("extraferm_")),
			:noise => n -> n .== NOISE_MODEL,
			:sampler => n -> n .== "simulated"
		)

		for thresh in [-2, -3, -4, -5, -6]
			_c = (-thresh - 2) / 4
			_d = subset(d,
				:correction => c -> startswith.(c, Ref("extraferm_$thresh"))
			)
			scatterlines!(ax, _d.k, _d.E, label=L"\tau=%$thresh", color=COLORS[_c])
			errorbars!(ax, _d.k, _d.E, _d.E_std, whiskerwidth=8, color=COLORS[_c])
			scatterlines!(ax_samples, _d.k, _d.actual_samples, label=label=L"\tau=%$thresh", color=COLORS[_c])
		end

		Legend(
			fig[2,1:2], [ax, ax_samples],
			orientation = :horizontal,
			merge = true,
			tellheight = true,
			# tellwidth = true,
			nbanks=2,
			margin=(0, 0, 0, 0),
			rowgap=-6
		)
		save("figures/extraferm.pdf", fig)
		fig
	end

	extraferm_plot_()
end

# ╔═╡ 91650efe-e3cd-48a8-abd0-80dc1b4aadc9
begin
	function plot_hardware()
		labels = [
			"raw", "postselect", "recovery",
			L"\tau = -2",
			L"\tau = -3",
			L"\tau = -4",
			L"\tau = -5",
			L"\tau = -6",
		]
		colors = [
			C_RANDOM, C_POSTSELECT, C_RECOVERY,
			COLORS[0/4],
			COLORS[1/4],
			COLORS[2/4],
			COLORS[3/4],
			COLORS[4/4],
		]
		
		fig = Figure(size = (72 * 3.5, 72 * 5))
		ax = Axis(
			fig[1,1],
			xticks=(1:length(labels), labels),
			xticklabelrotation=pi/4,
			ylabel="E (Eh)",
			title="hardware",
			titlealign=:left
		)

		hf = hlines!(ax, water_ref_vals["HF"], label="HF", linestyle=:dash)
		fci = hlines!(ax, water_ref_vals["FCI"], label="FCI", linestyle=:dash)
		df = subset(
			water_df,
			:sampler => s -> s .== "hardware_agg",
			:correction => c -> c .!= "extraferm_-1"
		)

		for (i, l) in enumerate(labels)
			scatter!(ax, [i], [df.E[i]], label=l, color=colors[i])
			errorbars!(ax, [i], [df.E[i]], [df.E_std[i]], whiskerwidth=8, color=colors[i])
		end
		Legend(fig[2, 1], ax, nbanks=2, rowgap=-6, margin=(0, 0, 0, 0), tellheight=true)
		save("figures/hardware_recovery.pdf", fig)
		fig
	end
	plot_hardware()
end

# ╔═╡ c2dd5768-c186-4076-9249-38e5b90b755f
begin
	fig_hardware = Figure()
	# plot_hardware(
	# 	fig_hardware[1,1];
	# 	denergy=water_df,
	# 	SAMPLER="hardware_agg",
	# 	NOISE="None"
	# )
	
	# plot_hardware(
	# 	fig_hardware[1,1];
	# 	denergy=new_stilbene,
	# 	SAMPLER="sing_090_1414",
	# 	NOISE="sing_090_1414_hardware_n1000000",
	# 	HF_ref=subset(
	# 		new_stilbene,
	# 		:sampler => s -> s .== "sing_090_1414_HF"
	# 	).E[1],
	# 	FCI_ref=subset(
	# 		new_stilbene,
	# 		:sampler => s -> s .== "sing_090_1414_CAS"
	# 	).E[1]
	# )

	plot_hardware(
		fig_hardware[1,1];
		denergy=FeS_df,
		SAMPLER="hardware",
		NOISE="fe4s4_ibm_boston_hardware_n4000000",
		HF_ref=-326.54741547557,
		FCI_ref=nothing
	)
	
	fig_hardware
end

# ╔═╡ 6c483179-a62c-468a-bcef-02ba1cee6f51
begin
	function opt_plot()
		fig = Figure(
			size = (72 * 3.5, 72 * 3.5)
		)
		ax = Axis(
			fig[1,1],
			ylabel="E (Eh)",
			xlabel="opt. level",
			title="circuit optimization",
			titlealign=:left
		)

		# Plot the reference values
		hf = hlines!(ax, water_ref_vals["HF"], label="HF", linestyle=:dash)
		fci = hlines!(ax, water_ref_vals["FCI"], label="FCI", linestyle=:dash)
		
		fez = subset(water_df, :sampler => s -> contains.(s, Ref("fezO")))
		fez[:, :opt_level] = zeros(Int, length(fez.k))
		for i in 0:3
			fez[contains.(fez.sampler, Ref("O$i")), :opt_level] .= i
		end
		subset!(fez,
			:sampler => s -> endswith.(s, Ref("agg")),
			:correction => r -> in.(r, Ref(["None", "postselect", "recovery"]))
		)
		sort!(fez, :opt_level)

		# d = subset(fez, :correction => r -> r .== "None")
		# scatterlines!(ax, d.opt_level, d.E, label="raw")
		# errorbars!(ax, d.opt_level, d.E, d.E_std, whiskerwidth=8)

		d = subset(fez, :correction => r -> r .== "None")
		scatterlines!(ax, d.opt_level, d.E, label="raw", color=C_RANDOM, marker=:utriangle)
		errorbars!(ax, d.opt_level, d.E, d.E_std, whiskerwidth=8, color=C_RANDOM)
		
		d = subset(fez, :correction => r -> r .== "postselect")
		scatterlines!(ax, d.opt_level, d.E, label="postselect", color=C_POSTSELECT, marker=:rect)
		errorbars!(ax, d.opt_level, d.E, d.E_std, whiskerwidth=8, color=C_POSTSELECT)

		d = subset(fez, :correction => r -> r .== "recovery")
		scatterlines!(ax, d.opt_level, d.E, label="recovery", color=C_RECOVERY, marker=:diamond)
		errorbars!(ax, d.opt_level, d.E, d.E_std, whiskerwidth=8, color=C_RECOVERY)
		axislegend(ax, loc=:tr, framevisible=false)
		save("figures/hardware_noise.pdf", fig)
		fig
	end
	opt_plot()
end

# ╔═╡ 16c6b7ee-5fe6-43aa-a071-97fbee24fa57
begin # Plot Aer Simulated models
	function plot_sim_error_()
		LABELS = Dict(
			"sim_dep" => "dep.",
			"sim_amp" => "amp. damp.",
			"sim_read" => "readout"
		)
		MARKERS = [:circle, :rect, :utriangle]
		XLABEl = "XX reps."
		fig = Figure(
			size = (72 * 3.5, 72 * 7.5)
		)
		ax = Axis(
			fig[1,1],
			ylabel="E (Eh)",
			title="a) energy",
			titlealign=:left
		)
		ax_1b = Axis(
			fig[2,1],
			ylabel = "1-body term (Eh)",
			title="b) 1-body term",
			titlealign=:left
		)

		ax_2b = Axis(
			fig[3,1],
			xlabel = "k",
			ylabel = "2-body terms (Eh)",
			title="c) 2-body terms",
			titlealign=:left
		)

		# Plot the reference values
		hf = hlines!(ax, water_ref_vals["HF"], label="HF", linestyle=:dash)
		fci = hlines!(ax, water_ref_vals["FCI"], label="FCI", linestyle=:dash)
		hlines!(ax_1b, -132.10307956450265, linestyle=:dash, color=WONG[1])
		hlines!(ax_2b, 47.9507168768452, linestyle=:dash, color=WONG[1])

		sim_dat = subset(
			water_df,
			:noise => n -> startswith.(n, Ref("sim")),
			:correction => c -> c .== "postselect",
			:k => k -> k .<= 0.075
		)

		# for (i, nm) in enumerate(["sim_dep", "sim_amp", "sim_read"])
		for (i, nm) in enumerate(["sim_dep", "sim_amp", "sim_read"])
			d = subset(sim_dat, :noise => n -> n .== nm)
			sort!(d, [:k])
			scatterlines!(ax, d.k, d.E, label=LABELS[nm], marker=MARKERS[i])
			errorbars!(ax, d.k, d.E, d.E_std, whiskerwidth=8)

			# Plot term contributions
			scatterlines!(ax_1b, d.k, d.body1, label=LABELS[nm], marker=MARKERS[i])
			scatterlines!(ax_2b, d.k, d.body2 .* 0.5, label=LABELS[nm], marker=MARKERS[i])
		end
		Legend(fig[4,1], ax, nbanks=2, tellheight=true, tellwith=true, rowgap=-6, margin=(0, 0, 0, 0))

		yspace = maximum(tight_yticklabel_spacing!, [ax, ax_1b, ax_2b]) + 16
		ax.yticklabelspace = yspace
		ax_1b.yticklabelspace = yspace
		ax_2b.yticklabelspace = yspace
		
		save("figures/sim_noise.pdf", fig)
		fig
	end
	plot_sim_error_()
end

# ╔═╡ 7c3ea6a8-5063-4920-87a2-ac6564c454a7
begin # Plot Aer Simulated models
	function plot_hw_error_()
		COMPUTER = "fez"
		
		LABELS = Dict(
			"None" => "raw",
			"postselect" => "postselect",
			"recovery" => "recovery",
			"boston" => "ibm_boston",
			"fez" => "ibm_fez"
		)
		COLORS = Dict(
			"None" => C_RANDOM,
			"postselect" => C_POSTSELECT,
			"recovery" => C_RECOVERY,
			"boston" => C_RANDOM,
			"fez" => C_POSTSELECT
		)
		MARKERS = [:circle, :rect, :utriangle]

		XLABEl = "XX reps."
		fig = Figure(
			size = (72 * 3.5, 72 * 7.5)
		)
		ax = Axis(
			fig[1,1],
			ylabel="E (Eh)",
			title="a) energy",
			titlealign=:left
		)
		ax_1b = Axis(
			fig[2, 1],
			ylabel = "1-body term (Eh)",
			title="b) 1-body term",
			titlealign=:left
		)

		ax_2b = Axis(
			fig[3, 1],
			# xlabel =XLABEl,
			ylabel = "2-body terms (Eh)",
			title="c) 2-body terms",
			titlealign=:left
		)
		ax_counts = Axis(
			fig[4, 1],
			xlabel =XLABEl,
			ylabel = "# samples",
			title="d) samples",
			titlealign=:left
		)


		# Plot the reference values
		# hf = hlines!(ax, water_ref_vals["HF"], label="HF", linestyle=:dash, color=:green)
		# fci = hlines!(ax, water_ref_vals["FCI"], label="FCI", linestyle=:dash, color=:red)
		# hlines!(ax_1b, -132.10307956450265, linestyle=:dash, color=:green)
		# hlines!(ax_2b, 47.9507168768452, linestyle=:dash, color=:green)

		sim_dat = subset(
			dd_df,
			:noise => n -> n .== COMPUTER,
		)

		for (i, nm) in enumerate(["boston", "fez"])
			d = subset(
				dd_df,
				:noise => n -> n .== nm,
				:correction => n -> n .== "postselect"
			)
			sort!(d, [:k])
			scatterlines!(ax, d.k, d.E, label=LABELS[nm], marker=MARKERS[i],  color=COLORS[nm])
			errorbars!(ax, d.k, d.E, d.E_std, whiskerwidth=8, color=COLORS[nm])

			# Plot term contributions
			scatterlines!(ax_1b, d.k, d.body1, label=LABELS[nm], marker=MARKERS[i], color=COLORS[nm])
			scatterlines!(ax_2b, d.k, d.body2 .* 0.5, label=LABELS[nm], marker=MARKERS[i], color=COLORS[nm])

			# Plot the # of samples
			scatterlines!(ax_counts, d.k, d.actual_samples, label=LABELS[nm], marker=MARKERS[i], color=COLORS[nm])
		end
		Legend(fig[5,1], ax, nbanks=2, tellheight=true, tellwith=true, rowgap=-6, margin=(0, 0, 0, 0))

		yspace = maximum(tight_yticklabel_spacing!, [ax, ax_1b, ax_2b, ax_counts]) + 20
		ax.yticklabelspace = yspace
		ax_1b.yticklabelspace = yspace
		ax_2b.yticklabelspace = yspace
		ax_counts.yticklabelspace = yspace

		save("figures/hw_noise.pdf", fig)
		fig
	end
	plot_hw_error_()
end

# ╔═╡ 759b4cdf-4eca-4da7-860d-d894977c8a03
begin
	function get_term_counts()
		hw_counts = vcat(
			DataFrame(CSV.File("counts_SIMULATOR.csv")),
			DataFrame(CSV.File("counts_DECOUPLING.csv"))
		)
		
		ref_d = subset(hw_counts, :correction => c -> c .== "None")
		select!(
			ref_d,
			Not([:correction, :n_samples, :S, :entropy_vN, :entropy_shan]),
			:n_samples => :ref_samples,
		)
		count_data = leftjoin(
			hw_counts, 
			ref_d,
			on=[:sampler, :noise, :k, :rot]
		)
		select!(count_data, All(), [:n_samples, :ref_samples] => ((a, b) -> a ./ b) => :rej_ratio)

		# Get the reference shannon entropy
	end
	hw_counts = get_term_counts()
end

# ╔═╡ 790f75f8-3213-4137-a200-4ac1e6f304f2
function plot_entropy(F::GridPosition; N_ROTS=27, title=nothing)
	ax = Axis(
		F,
		xlabel="k",
		ylabel="S(ρ)"
	)
	if !isnothing(title)
		ax.title = title
	end
	d = subset(
		hw_counts,
		:noise => n -> n .== "sim_dep",
		:correction => c -> c .== "None",
	)
	rots = unique(d.rot)
	sort!(rots)
	_REF_SHANNON = REF_SHANNON[1:N_ROTS]
	_REF_SHANNON = CZ_COUNTS[1:N_ROTS]
	snorm = maximum(_REF_SHANNON) - minimum(_REF_SHANNON)
	smin = minimum(_REF_SHANNON)
	ref_entropy = zeros(length(unique(d.k)))
	for r in rots[1:N_ROTS]
		if r == 16
			continue
		end
		_color = r/N_ROTS
		_color = (_REF_SHANNON[r + 1] - smin) / snorm
		_d = subset(d, :rot => n -> n .== r)

		if r == 0
			ref_entropy = _d.entropy_vN
		end
		
		#scatterlines!(ax, _d.k, _d.entropy_vN, color=COLORS[_color], label="R$r, #CZ=$(_REF_SHANNON[r+1])")
		lines!(ax, _d.k, _d.entropy_vN, color=COLORS[_color], label="R$r, #CZ=$(_REF_SHANNON[r+1])")
	end
	
	# Colorbar(
	# 	fig[2, 1:2],
	# 	vertical=false,
	# 	limits=(minimum(_REF_SHANNON), maximum(_REF_SHANNON)),
	# 	colormap=:rainbow,
	# 	label="#CZ Gates",
	# 	tellheight=true
	# )
	ax
end

# ╔═╡ 655e7a6f-950b-4884-8fe4-113969fab9a7
# First bank of figures: introduce errors and correction strategies
begin
	function plot_fig3()
		fig = Figure(size=(7.5 * 72, 5 * 72))

		ax_hw = plot_hardware(
			fig[1,1];
			denergy=water_df,
			SAMPLER="hardware_agg",
			NOISE="None",
			title="a) Water"
		)
		
		ax_hw_stilbene = plot_hardware(
			fig[1,2];
			denergy=new_stilbene,
			SAMPLER="sing_090_1414",
			NOISE="sing_090_1414_hardware_n1000000",
			HF_ref=subset(
				new_stilbene,
				:sampler => s -> s .== "sing_090_1414_HF"
			).E[1],
			FCI_ref=subset(
				new_stilbene,
				:sampler => s -> s .== "sing_090_1414_CAS"
			).E[1],
			title="b) Stilbene"
		)
		xlims!(ax_hw_stilbene, 0, 4)
	
		ax_hw_FeS = plot_hardware(
			fig[1,3];
			denergy=FeS_df,
			SAMPLER="hardware",
			NOISE="fe4s4_ibm_boston_hardware_n4000000",
			HF_ref=-326.54741547557,
			FCI_ref=-326.54741547557 - 0.7, # From plot in chemistry beyond paper. Cannot find source
			title="c) [4Fe4S]"
			
		)
		xlims!(ax_hw_FeS, 0, 4)
		
		xlims!(ax_hw, 0, 4)
		ax_reps = plot_hw_error(fig[2,1]; title="d) identity repetitions")
		axislegend(
			ax_reps;
			nbanks=2,
			framevisible=false,
			valign=:top,
			halign=:center,
			margin=[0,0,0,0],
			colgap=6
		)
		linkyaxes!(ax_hw, ax_reps)
		
		ax_sim = plot_sim_error(fig[2,2]; title="e) model noise")
		axislegend(
			ax_sim;
			nbanks=2,
			framevisible=false,
			halign=:left,
			valign=:top,
			margin=[0,0,0,0],
			colgap=6
		)
		ax_sim.xlabel = "k"

		S_layout = GridLayout(fig[2,3])
		ax_S = plot_entropy(S_layout[1:2,1]; title="f) entropy")
				Label(S_layout[1,2], rich("# CZ", font=:regular))
		Colorbar(
			S_layout[2, 2],
			vertical=true,
			limits=(48, 80),
			colormap=:rainbow,
			# label="#CZ Gates",
			tellheight=true,
		)
		# Legend(
		# 	fig[3,1],
		# 	ax_hw,
		# 	tellwidth=false,
		# 	tellheight=true,
		# 	orientation=:horizontal,
		# 	nbanks=2
		# )
		# Legend(
		# 	fig[3,2],
		# 	ax_sim,
		# 	tellwidth=false,
		# 	tellheight=true,
		# 	orientation=:horizontal,
		# 	nbanks=3
		# )
		save("figures/hardware.pdf", fig)
		fig
	end
	plot_fig3()
end

# ╔═╡ e55f6fad-2794-41d7-a232-32175a8586b4
begin
	function plot_entropy_()
		N_ROTS = 27 # Maximum for this system
		fig = Figure(
			size = (72 * 7.5, 72 * 4.0)
		)
		ax = Axis(
			fig[1,1],
			xlabel="k",
			ylabel="S(ρ)"
		)
		ax_delta = Axis(
			fig[1,2],
			xlabel="k",
			ylabel="S(ρ) - S(ρ_R0)"
		)
		d = subset(
			hw_counts,
			:noise => n -> n .== "sim_dep",
			:correction => c -> c .== "None",
		)
		rots = unique(d.rot)
		sort!(rots)
		_REF_SHANNON = REF_SHANNON[1:N_ROTS]
		_REF_SHANNON = CZ_COUNTS[1:N_ROTS]
		snorm = maximum(_REF_SHANNON) - minimum(_REF_SHANNON)
		smin = minimum(_REF_SHANNON)
		ref_entropy = zeros(length(unique(d.k)))
		for r in rots[1:N_ROTS]
			_color = r/N_ROTS
			_color = (_REF_SHANNON[r + 1] - smin) / snorm
			_d = subset(d, :rot => n -> n .== r)

			if r == 0
				ref_entropy = _d.entropy_vN
			end
			
			scatterlines!(ax, _d.k, _d.entropy_vN, color=COLORS[_color], label="R$r, #CZ=$(_REF_SHANNON[r+1])", markersize=6)
			scatterlines!(ax_delta, _d.k, _d.entropy_vN .- ref_entropy, color=COLORS[_color], label="R$r, #CZ=$(_REF_SHANNON[r+1])", markersize=6)
		end
		
		Colorbar(
			fig[2, 1:2],
			vertical=false,
			limits=(minimum(_REF_SHANNON), maximum(_REF_SHANNON)),
			colormap=:rainbow,
			label="#CZ Gates",
			tellheight=true
		)
		# Legend(fig[2,1:2], ax, loc=:lr, orientation=:horizontal)
		fig
	end
	plot_entropy_()
end

# ╔═╡ 61d4b880-5203-409f-8367-f2a904defa1d
begin
	function importance_score(S, rej_ratio)
		S = S / sum(S) # Renormalize
		sum(rej_ratio .* S)
	end

	body1 = subset(
		hw_counts,
		:rot => r -> r .== 0
	)
	select!(body1, Not([:rot, :n_samples, :ref_samples]))
	
	body2 = subset(
		hw_counts,
		:rot => r -> r .> 0
	)
	select!(body2, Not([:n_samples, :ref_samples]))
	body2 = combine(
		groupby(body2, [:sampler, :noise, :correction, :k]),
		:S => sum => :S,
		[:S, :rej_ratio] => importance_score => :rej_ratio,
	)

	R = leftjoin(body1, body2, on=[:sampler, :noise, :correction, :k], renamecols="1" => "2")
	select!(R, All(), [:rej_ratio1, :rej_ratio2] => ((a, b) -> b ./ a) => :ratio)
	sort!(R, [:sampler, :noise, :correction, :k])
end

# ╔═╡ 759f8031-d953-499d-9168-afc426685089
begin
	function plt_ratios()
		fig = Figure()
		ax = Axis(fig[1,1])
		LINESTYLES = [:solid, :dash, :dot]
		for i in [0, 1, 2]
			d = subset(
				hw_counts,
				# :noise => n -> n .== "fez",
				:noise => n -> n .== "sim_dep",
				:correction => c -> c .== "postselect",
				:rot => r -> r .== i
			)
			scatterlines!(ax, d.k, d.rej_ratio, color=C_POSTSELECT, label="R$i - depolarizing", linestyle=LINESTYLES[i + 1])

			d = subset(
				hw_counts,
				# :noise => n -> n .== "boston",
				:noise => n -> n .== "sim_read",
				:correction => c -> c .== "postselect",
				:rot => r -> r .== i
			)
			scatterlines!(ax, d.k, d.rej_ratio, color=C_RANDOM, label="R$i - readout", linestyle=LINESTYLES[i + 1])
		end
		# scatterlines(d.k, d.ratio)

		# d = subset(
		# 	R,
		# 	:noise => n -> n .== "fez",
		# 	:correction => c -> c .== "postselect"
		# )
		# # scatterlines(d.k, d.rej_ratio1)
		# # scatterlines!(d.k, d.rej_ratio2)
		# scatterlines!(d.k, d.ratio)
		axislegend(ax)
		ax.xlabel = "XX Reps"
		ax.ylabel = L"N_{post} / N_{shots}"
		fig
	end
	plt_ratios()
end

# ╔═╡ 5642a31a-a00f-47ba-b6e2-cd0dc7f332aa
begin
	function plot_IBMReport()
		fig = Figure(
			size = (72 * 7.5, 72 * 5.0)
		)
		ax_energy = Axis(
			fig[1:2,1],
			xlabel="k",
			ylabel="E (Eh)",
			title="a) recovery strategies",
			titlealign=:left
		)
		ax_entropy = Axis(
			fig[1:2,2],
			xlabel="k",
			ylabel="S(ρ)",
			title="b) von Neumann entropy",
			titlealign=:left
		)
		d = subset(
			hw_counts,
			:noise => n -> n .== "sim_dep",
			:correction => c -> c .== "None",
		)
		rots = unique(d.rot)
		sort!(rots)
		_REF_SHANNON = REF_SHANNON[1:N_ROTS]
		_REF_SHANNON = CZ_COUNTS[1:N_ROTS]
		snorm = maximum(_REF_SHANNON) - minimum(_REF_SHANNON)
		smin = minimum(_REF_SHANNON)
		ref_entropy = zeros(length(unique(d.k)))
		for r in rots[1:N_ROTS]
			_color = r/N_ROTS
			_color = (_REF_SHANNON[r + 1] - smin) / snorm
			_d = subset(d, :rot => n -> n .== r)
			
			scatterlines!(ax_entropy, _d.k, _d.entropy_vN, color=COLORS[_color], label="R$r, #CZ=$(_REF_SHANNON[r+1])", markersize=6)
		end
		hlines!(ax_energy, water_ref_vals["HF"], label="HF", linestyle=:dash)
		# hlines!(ax_energy, water_ref_vals["random"], label="random", linestyle=:dash)
		# hlines!(ax_energy, water_ref_vals["valid"], label="valid noise", linestyle=:dash)
		plot_energies!(ax_energy, water_df; sampler="simulated")

		Legend(
			fig[3, 1],
			ax_energy,
			tellwidth=false,
			tellheight=true,
			nbanks=2,
			rowgap=-6
			
		)
		# rowgap!(fig.layout, 1, 0)
		Colorbar(
			fig[3, 2],
			vertical=false,
			limits=(minimum(_REF_SHANNON), maximum(_REF_SHANNON)),
			colormap=:rainbow,
			label="#CZ Gates",
			tellheight=true,
			flipaxis=false
		)
		fig
	end
	plot_IBMReport()
end

# ╔═╡ f83e2b03-fbbf-4dda-acff-a793fff2f9fc
subset(
				hw_counts,
				# :noise => n -> n .== "boston",
				:noise => n -> startswith.(n, Ref("sim")),
				:correction => c -> c .== "postselect",
				:rot => r -> r .== 1
			)

# ╔═╡ 8da5b207-c6e0-43f9-b0b1-abbddbeb353f
begin
	d = subset(
		hw_counts,
		# :noise => n -> n .== "sim_dep",
		:noise => n -> n .== "fez",
		:correction => c -> c.=="postselect",
		:rot => r -> in.(r, Ref([1,2]))
	)
	d1 = subset(d, :rot => r -> r .== 1)
	select!(d1, Not([:rot, :n_samples, :ref_samples, :rej_ratio, :S]), :rej_ratio => :r1)
	d2 = subset(d, :rot => r -> r .== 2)
	select!(d2, Not([:rot, :n_samples, :ref_samples, :rej_ratio, :S]), :rej_ratio => :r2)
	rej_data = leftjoin(d1, d2, on=[:sampler, :noise, :correction, :k])
	select!(
		rej_data,
		All(),
		[:r1, :r2] => ((r1, r2) -> r1 .- r2) => :rej_dev,
	)
	select!(
		rej_data,
		All(),
		[:rej_dev, :r1] => ((rej, r1) -> rej ./ (1 .- r1)) => :p_rej_dev
	)
end

# ╔═╡ abb16a17-ef06-479a-9ae1-580a0a6bc4bd
begin
	function plot_debug()
		fig = Figure()
		ax = Axis(fig[1,1])

		scatterlines!(ax, rej_data.k, rej_data.p_rej_dev)
		# scatterlines(d.k, d.ratio)

		# axislegend(ax)
		ax.xlabel = "XX Reps"
		ax.ylabel = L"N_{post} / N_{shots}"
		fig
	end
	plot_debug()
end

# ╔═╡ 13268ec3-a1de-409a-b0bb-85ed867fe331
binomial(10,5)^2

# ╔═╡ 470b4b06-61c2-46dc-ab36-6707524977f5
binomial(14,7)^2

# ╔═╡ 00000000-0000-0000-0000-000000000001
PLUTO_PROJECT_TOML_CONTENTS = """
[deps]
CSV = "336ed68f-0bac-5ca0-87d4-7b16caf5d00b"
CairoMakie = "13f3f980-e62b-5c42-98c6-ff1f3baf88f0"
ColorSchemes = "35d6a980-a343-548e-a6ea-1d62b119f2f4"
DataFrames = "a93c6f00-e57d-5684-b7b6-d8193f3e46c0"
LaTeXStrings = "b964fa9f-0449-5b57-a5c2-d3ea65f4040f"
LinearAlgebra = "37e2e46d-f89d-539d-b4ee-838fcccc9c8e"
Makie = "ee78f7c6-11fb-53f2-987a-cfe4a2b5a57a"
PlutoUI = "7f904dfe-b85e-4ff6-b463-dae2292396a8"
Statistics = "10745b16-79ce-11e8-11f9-7d13ad32a3b2"

[compat]
CSV = "~0.10.16"
CairoMakie = "~0.15.11"
ColorSchemes = "~3.31.0"
DataFrames = "~1.8.2"
LaTeXStrings = "~1.4.0"
Makie = "~0.24.11"
PlutoUI = "~0.7.83"
"""

# ╔═╡ 00000000-0000-0000-0000-000000000002
PLUTO_MANIFEST_TOML_CONTENTS = """
# This file is machine-generated - editing it directly is not advised

julia_version = "1.12.6"
manifest_format = "2.0"
project_hash = "9969cf3d2db3e5ae92ac27fc4edf4b6a81c11ec0"

[[deps.AbstractFFTs]]
deps = ["LinearAlgebra"]
git-tree-sha1 = "d92ad398961a3ed262d8bf04a1a2b8340f915fef"
uuid = "621f4979-c628-5d54-868e-fcf4e3e8185c"
version = "1.5.0"
weakdeps = ["ChainRulesCore", "Test"]

    [deps.AbstractFFTs.extensions]
    AbstractFFTsChainRulesCoreExt = "ChainRulesCore"
    AbstractFFTsTestExt = "Test"

[[deps.AbstractPlutoDingetjes]]
git-tree-sha1 = "6c3913f4e9bdf6ba3c08041a446fb1332716cbc2"
uuid = "6e696c72-6542-2067-7265-42206c756150"
version = "1.4.0"

[[deps.AbstractTrees]]
git-tree-sha1 = "2d9c9a55f9c93e8887ad391fbae72f8ef55e1177"
uuid = "1520ce14-60c1-5f80-bbc7-55ef81b5835c"
version = "0.4.5"

[[deps.Adapt]]
deps = ["LinearAlgebra"]
git-tree-sha1 = "7715e5b2b186c4d9b664d299d2c9e48b9a778c88"
uuid = "79e6a3ab-5dfb-504d-930d-738a2a938a0e"
version = "4.6.1"
weakdeps = ["SparseArrays", "StaticArrays"]

    [deps.Adapt.extensions]
    AdaptSparseArraysExt = "SparseArrays"
    AdaptStaticArraysExt = "StaticArrays"

[[deps.AdaptivePredicates]]
git-tree-sha1 = "7e651ea8d262d2d74ce75fdf47c4d63c07dba7a6"
uuid = "35492f91-a3bd-45ad-95db-fcad7dcfedb7"
version = "1.2.0"

[[deps.AliasTables]]
deps = ["PtrArrays", "Random"]
git-tree-sha1 = "9876e1e164b144ca45e9e3198d0b689cadfed9ff"
uuid = "66dad0bd-aa9a-41b7-9441-69ab47430ed8"
version = "1.1.3"

[[deps.Animations]]
deps = ["Colors"]
git-tree-sha1 = "e092fa223bf66a3c41f9c022bd074d916dc303e7"
uuid = "27a7e980-b3e6-11e9-2bcd-0b925532e340"
version = "0.4.2"

[[deps.ArgTools]]
uuid = "0dad84c5-d112-42e6-8d28-ef12dabb789f"
version = "1.1.2"

[[deps.Artifacts]]
uuid = "56f22d72-fd6d-98f1-02f0-08ddc0907c33"
version = "1.11.0"

[[deps.Automa]]
deps = ["PrecompileTools", "TranscodingStreams"]
git-tree-sha1 = "94eab0b3ccdcac361188cc661daf69d4433c1818"
uuid = "67c07d97-cdcb-5c2c-af73-a7f9c32a568b"
version = "1.2.0"

[[deps.AxisAlgorithms]]
deps = ["LinearAlgebra", "Random", "SparseArrays", "WoodburyMatrices"]
git-tree-sha1 = "01b8ccb13d68535d73d2b0c23e39bd23155fb712"
uuid = "13072b0f-2c55-5437-9ae7-d433b7a33950"
version = "1.1.0"

[[deps.AxisArrays]]
deps = ["Dates", "IntervalSets", "IterTools", "RangeArrays"]
git-tree-sha1 = "4126b08903b777c88edf1754288144a0492c05ad"
uuid = "39de3d68-74b9-583c-8d2d-e117c070f3a9"
version = "0.4.8"

[[deps.Base64]]
uuid = "2a0f44e3-6c83-55bd-87e4-b1978d98bd5f"
version = "1.11.0"

[[deps.BaseDirs]]
git-tree-sha1 = "bca794632b8a9bbe159d56bf9e31c422671b35e0"
uuid = "18cc8868-cbac-4acf-b575-c8ff214dc66f"
version = "1.3.2"

[[deps.Bzip2_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl"]
git-tree-sha1 = "1b96ea4a01afe0ea4090c5c8039690672dd13f2e"
uuid = "6e34b625-4abd-537c-b88f-471c36dfa7a0"
version = "1.0.9+0"

[[deps.CEnum]]
git-tree-sha1 = "389ad5c84de1ae7cf0e28e381131c98ea87d54fc"
uuid = "fa961155-64e5-5f13-b03f-caf6b980ea82"
version = "0.5.0"

[[deps.CRC32c]]
uuid = "8bf52ea8-c179-5cab-976a-9e18b702a9bc"
version = "1.11.0"

[[deps.CRlibm]]
deps = ["CRlibm_jll"]
git-tree-sha1 = "66188d9d103b92b6cd705214242e27f5737a1e5e"
uuid = "96374032-68de-5a5b-8d9e-752f78720389"
version = "1.0.2"

[[deps.CRlibm_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl", "Pkg"]
git-tree-sha1 = "e329286945d0cfc04456972ea732551869af1cfc"
uuid = "4e9b3aee-d8a1-5a3d-ad8b-7d824db253f0"
version = "1.0.1+0"

[[deps.CSV]]
deps = ["CodecZlib", "Dates", "FilePathsBase", "InlineStrings", "Mmap", "Parsers", "PooledArrays", "PrecompileTools", "SentinelArrays", "Tables", "Unicode", "WeakRefStrings", "WorkerUtilities"]
git-tree-sha1 = "8d8e0b0f350b8e1c91420b5e64e5de774c2f0f4d"
uuid = "336ed68f-0bac-5ca0-87d4-7b16caf5d00b"
version = "0.10.16"

[[deps.Cairo]]
deps = ["Cairo_jll", "Colors", "Glib_jll", "Graphics", "Libdl", "Pango_jll"]
git-tree-sha1 = "71aa551c5c33f1a4415867fe06b7844faadb0ae9"
uuid = "159f3aea-2a34-519c-b102-8c37f9878175"
version = "1.1.1"

[[deps.CairoMakie]]
deps = ["CRC32c", "Cairo", "Cairo_jll", "Colors", "FileIO", "FreeType", "GeometryBasics", "LinearAlgebra", "Makie", "PrecompileTools"]
git-tree-sha1 = "1a063740329b7ee9ec602505c41cccb8500b637d"
uuid = "13f3f980-e62b-5c42-98c6-ff1f3baf88f0"
version = "0.15.11"

[[deps.Cairo_jll]]
deps = ["Artifacts", "Bzip2_jll", "CompilerSupportLibraries_jll", "Fontconfig_jll", "FreeType2_jll", "Glib_jll", "JLLWrappers", "Libdl", "Pixman_jll", "Xorg_libXext_jll", "Xorg_libXrender_jll", "Zlib_jll", "libpng_jll"]
git-tree-sha1 = "1fa950ebc3e37eccd51c6a8fe1f92f7d86263522"
uuid = "83423d85-b0ee-5818-9007-b63ccbeb887a"
version = "1.18.7+0"

[[deps.ChainRulesCore]]
deps = ["Compat", "LinearAlgebra"]
git-tree-sha1 = "12177ad6b3cad7fd50c8b3825ce24a99ad61c18f"
uuid = "d360d2e6-b24c-11e9-a2a3-2a2ae2dbcce4"
version = "1.26.1"
weakdeps = ["SparseArrays"]

    [deps.ChainRulesCore.extensions]
    ChainRulesCoreSparseArraysExt = "SparseArrays"

[[deps.CodecZlib]]
deps = ["TranscodingStreams", "Zlib_jll"]
git-tree-sha1 = "962834c22b66e32aa10f7611c08c8ca4e20749a9"
uuid = "944b1d66-785c-5afd-91f1-9de20f533193"
version = "0.7.8"

[[deps.CodecZstd]]
deps = ["TranscodingStreams", "Zstd_jll"]
git-tree-sha1 = "da54a6cd93c54950c15adf1d336cfd7d71f51a56"
uuid = "6b39b394-51ab-5f42-8807-6242bab2b4c2"
version = "0.8.7"

[[deps.ColorBrewer]]
deps = ["Colors", "JSON"]
git-tree-sha1 = "07da79661b919001e6863b81fc572497daa58349"
uuid = "a2cac450-b92f-5266-8821-25eda20663c8"
version = "0.4.2"

[[deps.ColorSchemes]]
deps = ["ColorTypes", "ColorVectorSpace", "Colors", "FixedPointNumbers", "PrecompileTools", "Random"]
git-tree-sha1 = "b0fd3f56fa442f81e0a47815c92245acfaaa4e34"
uuid = "35d6a980-a343-548e-a6ea-1d62b119f2f4"
version = "3.31.0"

[[deps.ColorTypes]]
deps = ["FixedPointNumbers", "Random"]
git-tree-sha1 = "67e11ee83a43eb71ddc950302c53bf33f0690dfe"
uuid = "3da002f7-5984-5a60-b8a6-cbb66c0b333f"
version = "0.12.1"
weakdeps = ["StyledStrings"]

    [deps.ColorTypes.extensions]
    StyledStringsExt = "StyledStrings"

[[deps.ColorVectorSpace]]
deps = ["ColorTypes", "FixedPointNumbers", "LinearAlgebra", "Requires", "Statistics", "TensorCore"]
git-tree-sha1 = "8b3b6f87ce8f65a2b4f857528fd8d70086cd72b1"
uuid = "c3611d14-8923-5661-9e6a-0046d554d3a4"
version = "0.11.0"
weakdeps = ["SpecialFunctions"]

    [deps.ColorVectorSpace.extensions]
    SpecialFunctionsExt = "SpecialFunctions"

[[deps.Colors]]
deps = ["ColorTypes", "FixedPointNumbers", "Reexport"]
git-tree-sha1 = "37ea44092930b1811e666c3bc38065d7d87fcc74"
uuid = "5ae59095-9a9b-59fe-a467-6f913c188581"
version = "0.13.1"

[[deps.Compat]]
deps = ["TOML", "UUIDs"]
git-tree-sha1 = "9d8a54ce4b17aa5bdce0ea5c34bc5e7c340d16ad"
uuid = "34da2185-b29b-5c13-b0c7-acf172513d20"
version = "4.18.1"
weakdeps = ["Dates", "LinearAlgebra"]

    [deps.Compat.extensions]
    CompatLinearAlgebraExt = "LinearAlgebra"

[[deps.CompilerSupportLibraries_jll]]
deps = ["Artifacts", "Libdl"]
uuid = "e66e0078-7015-5450-92f7-15fbd957f2ae"
version = "1.3.0+1"

[[deps.ComputePipeline]]
deps = ["Observables", "Preferences"]
git-tree-sha1 = "7bc84b769c1d384315e7b5c4ac03a6c303e6cf35"
uuid = "95dc2771-c249-4cd0-9c9f-1f3b4330693c"
version = "0.1.8"

[[deps.ConstructionBase]]
git-tree-sha1 = "b4b092499347b18a015186eae3042f72267106cb"
uuid = "187b0558-2788-49d3-abe0-74a17ed4e7c9"
version = "1.6.0"
weakdeps = ["IntervalSets", "LinearAlgebra", "StaticArrays"]

    [deps.ConstructionBase.extensions]
    ConstructionBaseIntervalSetsExt = "IntervalSets"
    ConstructionBaseLinearAlgebraExt = "LinearAlgebra"
    ConstructionBaseStaticArraysExt = "StaticArrays"

[[deps.Contour]]
git-tree-sha1 = "439e35b0b36e2e5881738abc8857bd92ad6ff9a8"
uuid = "d38c429a-6771-53c6-b99e-75d170b6e991"
version = "0.6.3"

[[deps.CoreMath]]
deps = ["CoreMath_jll"]
git-tree-sha1 = "8c0480f92b1b1796239156a1b9b1bfb1b39499b4"
uuid = "b7a15901-be09-4a0e-87d2-2e66b0e09b5a"
version = "0.1.0"

[[deps.CoreMath_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl"]
git-tree-sha1 = "a692a4c1dc59a4b8bc0b6403876eb3250fde2bc3"
uuid = "a38c48d9-6df1-5ac9-9223-b6ada3b5572b"
version = "0.1.0+0"

[[deps.Crayons]]
git-tree-sha1 = "249fe38abf76d48563e2f4556bebd215aa317e15"
uuid = "a8cc5b0e-0ffa-5ad4-8c14-923d3ee1735f"
version = "4.1.1"

[[deps.DataAPI]]
git-tree-sha1 = "abe83f3a2f1b857aac70ef8b269080af17764bbe"
uuid = "9a962f9c-6df0-11e9-0e5d-c546b8b5ee8a"
version = "1.16.0"

[[deps.DataFrames]]
deps = ["Compat", "DataAPI", "DataStructures", "Future", "InlineStrings", "InvertedIndices", "IteratorInterfaceExtensions", "LinearAlgebra", "Markdown", "Missings", "PooledArrays", "PrecompileTools", "PrettyTables", "Printf", "Random", "Reexport", "SentinelArrays", "SortingAlgorithms", "Statistics", "TableTraits", "Tables", "Unicode"]
git-tree-sha1 = "5fab31e2e01e70ad66e3e24c968c264d1cf166d6"
uuid = "a93c6f00-e57d-5684-b7b6-d8193f3e46c0"
version = "1.8.2"

[[deps.DataStructures]]
deps = ["OrderedCollections"]
git-tree-sha1 = "6fb53a69613a0b2b68a0d12671717d307ab8b24e"
uuid = "864edb3b-99cc-5e75-8d2d-829cb0a9cfe8"
version = "0.19.5"

[[deps.DataValueInterfaces]]
git-tree-sha1 = "bfc1187b79289637fa0ef6d4436ebdfe6905cbd6"
uuid = "e2d170a0-9d28-54be-80f0-106bbe20a464"
version = "1.0.0"

[[deps.Dates]]
deps = ["Printf"]
uuid = "ade2ca70-3891-5945-98fb-dc099432e06a"
version = "1.11.0"

[[deps.DelaunayTriangulation]]
deps = ["AdaptivePredicates", "EnumX", "ExactPredicates", "Random"]
git-tree-sha1 = "c55f5a9fd67bdbc8e089b5a3111fe4292986a8e8"
uuid = "927a84f5-c5f4-47a5-9785-b46e178433df"
version = "1.6.6"

[[deps.Distributed]]
deps = ["Random", "Serialization", "Sockets"]
uuid = "8ba89e20-285c-5b6f-9357-94700520ee1b"
version = "1.11.0"

[[deps.Distributions]]
deps = ["AliasTables", "FillArrays", "LinearAlgebra", "PDMats", "Printf", "QuadGK", "Random", "SpecialFunctions", "Statistics", "StatsAPI", "StatsBase", "StatsFuns"]
git-tree-sha1 = "3c8a0a9a6d4a10bdfb6b751bd2b6051ed3e25fd4"
uuid = "31c24e10-a181-5473-b8eb-7969acd0382f"
version = "0.25.127"

    [deps.Distributions.extensions]
    DistributionsChainRulesCoreExt = "ChainRulesCore"
    DistributionsDensityInterfaceExt = "DensityInterface"
    DistributionsSparseConnectivityTracerExt = "SparseConnectivityTracer"
    DistributionsTestExt = "Test"

    [deps.Distributions.weakdeps]
    ChainRulesCore = "d360d2e6-b24c-11e9-a2a3-2a2ae2dbcce4"
    DensityInterface = "b429d917-457f-4dbc-8f4c-0cc954292b1d"
    SparseConnectivityTracer = "9f842d2f-2579-4b1d-911e-f412cf18a3f5"
    Test = "8dfed614-e22c-5e08-85e1-65c5234f0b40"

[[deps.DocStringExtensions]]
git-tree-sha1 = "7442a5dfe1ebb773c29cc2962a8980f47221d76c"
uuid = "ffbed154-4ef7-542d-bbb7-c09d3a79fcae"
version = "0.9.5"

[[deps.Downloads]]
deps = ["ArgTools", "FileWatching", "LibCURL", "NetworkOptions"]
uuid = "f43a241f-c20a-4ad4-852c-f6b1247861c6"
version = "1.7.0"

[[deps.EarCut_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl", "Pkg"]
git-tree-sha1 = "e3290f2d49e661fbd94046d7e3726ffcb2d41053"
uuid = "5ae413db-bbd1-5e63-b57d-d24a61df00f5"
version = "2.2.4+0"

[[deps.EnumX]]
git-tree-sha1 = "c49898e8438c828577f04b92fc9368c388ac783c"
uuid = "4e289a0a-7415-4d19-859d-a7e5c4648b56"
version = "1.0.7"

[[deps.ExactPredicates]]
deps = ["IntervalArithmetic", "Random", "StaticArrays"]
git-tree-sha1 = "83231673ea4d3d6008ac74dc5079e77ab2209d8f"
uuid = "429591f6-91af-11e9-00e2-59fbe8cec110"
version = "2.2.9"

[[deps.Expat_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl"]
git-tree-sha1 = "c307cd83373868391f3ac30b41530bc5d5d05d08"
uuid = "2e619515-83b5-522b-bb60-26c02a35a201"
version = "2.8.1+0"

[[deps.FFMPEG_jll]]
deps = ["Artifacts", "Bzip2_jll", "FreeType2_jll", "FriBidi_jll", "JLLWrappers", "LAME_jll", "Libdl", "Ogg_jll", "OpenSSL_jll", "Opus_jll", "PCRE2_jll", "Zlib_jll", "libaom_jll", "libass_jll", "libfdk_aac_jll", "libva_jll", "libvorbis_jll", "x264_jll", "x265_jll"]
git-tree-sha1 = "cac41ca6b2d399adfc95e51240566f8a60a80806"
uuid = "b22a6f82-2f65-5046-a5b2-351ab43fb4e5"
version = "8.1.0+0"

[[deps.FFTA]]
deps = ["AbstractFFTs", "DocStringExtensions", "LinearAlgebra", "MuladdMacro", "Primes", "Random", "Reexport"]
git-tree-sha1 = "65e55303b72f4a567a51b174dd2c47496efeb95a"
uuid = "b86e33f2-c0db-4aa1-a6e0-ab43e668529e"
version = "0.3.1"

[[deps.FileIO]]
deps = ["Pkg", "Requires", "UUIDs"]
git-tree-sha1 = "8e9c059d6857607253e837730dbf780b6b151acd"
uuid = "5789e2e9-d7fb-5bc7-8068-2c6fae9b9549"
version = "1.19.0"

    [deps.FileIO.extensions]
    HTTPExt = "HTTP"

    [deps.FileIO.weakdeps]
    HTTP = "cd3eb016-35fb-5094-929b-558a96fad6f3"

[[deps.FilePaths]]
deps = ["FilePathsBase", "MacroTools", "Reexport"]
git-tree-sha1 = "a1b2fbfe98503f15b665ed45b3d149e5d8895e4c"
uuid = "8fc22ac5-c921-52a6-82fd-178b2807b824"
version = "0.9.0"

    [deps.FilePaths.extensions]
    FilePathsGlobExt = "Glob"
    FilePathsURIParserExt = "URIParser"
    FilePathsURIsExt = "URIs"

    [deps.FilePaths.weakdeps]
    Glob = "c27321d9-0574-5035-807b-f59d2c89b15c"
    URIParser = "30578b45-9adc-5946-b283-645ec420af67"
    URIs = "5c2747f8-b7ea-4ff2-ba2e-563bfd36b1d4"

[[deps.FilePathsBase]]
deps = ["Compat", "Dates"]
git-tree-sha1 = "3bab2c5aa25e7840a4b065805c0cdfc01f3068d2"
uuid = "48062228-2e41-5def-b9a4-89aafe57970f"
version = "0.9.24"
weakdeps = ["Mmap", "Test"]

    [deps.FilePathsBase.extensions]
    FilePathsBaseMmapExt = "Mmap"
    FilePathsBaseTestExt = "Test"

[[deps.FileWatching]]
uuid = "7b1f6079-737a-58dc-b8bc-7a2ca5c1b5ee"
version = "1.11.0"

[[deps.FillArrays]]
deps = ["LinearAlgebra"]
git-tree-sha1 = "2f979084d1e13948a3352cf64a25df6bd3b4dca3"
uuid = "1a297f60-69ca-5386-bcde-b61e274b549b"
version = "1.16.0"
weakdeps = ["PDMats", "SparseArrays", "StaticArrays", "Statistics"]

    [deps.FillArrays.extensions]
    FillArraysPDMatsExt = "PDMats"
    FillArraysSparseArraysExt = "SparseArrays"
    FillArraysStaticArraysExt = "StaticArrays"
    FillArraysStatisticsExt = "Statistics"

[[deps.FixedPointNumbers]]
deps = ["Random", "Statistics"]
git-tree-sha1 = "59af96b98217c6ef4ae0dfe065ac7c20831d1a84"
uuid = "53c48c17-4a7d-5ca2-90c5-79b7896eea93"
version = "0.8.6"

[[deps.Fontconfig_jll]]
deps = ["Artifacts", "Bzip2_jll", "Expat_jll", "FreeType2_jll", "JLLWrappers", "Libdl", "Libuuid_jll", "Zlib_jll"]
git-tree-sha1 = "f85dac9a96a01087df6e3a749840015a0ca3817d"
uuid = "a3f928ae-7b40-5064-980b-68af3947d34b"
version = "2.17.1+0"

[[deps.Format]]
git-tree-sha1 = "9c68794ef81b08086aeb32eeaf33531668d5f5fc"
uuid = "1fa38f19-a742-5d3f-a2b9-30dd87b9d5f8"
version = "1.3.7"

[[deps.FreeType]]
deps = ["CEnum", "FreeType2_jll"]
git-tree-sha1 = "907369da0f8e80728ab49c1c7e09327bf0d6d999"
uuid = "b38be410-82b0-50bf-ab77-7b57e271db43"
version = "4.1.1"

[[deps.FreeType2_jll]]
deps = ["Artifacts", "Bzip2_jll", "JLLWrappers", "Libdl", "Zlib_jll"]
git-tree-sha1 = "70329abc09b886fd2c5d94ad2d9527639c421e3e"
uuid = "d7e528f0-a631-5988-bf34-fe36492bcfd7"
version = "2.14.3+1"

[[deps.FreeTypeAbstraction]]
deps = ["BaseDirs", "ColorVectorSpace", "Colors", "FreeType", "GeometryBasics", "Mmap"]
git-tree-sha1 = "4ebb930ef4a43817991ba35db6317a05e59abd11"
uuid = "663a7486-cb36-511b-a19d-713bb74d65c9"
version = "0.10.8"

[[deps.FriBidi_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl"]
git-tree-sha1 = "7a214fdac5ed5f59a22c2d9a885a16da1c74bbc7"
uuid = "559328eb-81f9-559d-9380-de523a88c83c"
version = "1.0.17+0"

[[deps.Future]]
deps = ["Random"]
uuid = "9fa8497b-333b-5362-9e8d-4d0656e87820"
version = "1.11.0"

[[deps.GeometryBasics]]
deps = ["EarCut_jll", "LinearAlgebra", "PrecompileTools", "Random", "StaticArrays"]
git-tree-sha1 = "364685f5ffde25deb1bbcfd5bb278a5c6b7a9b37"
uuid = "5c1252a2-5f33-56bf-86c9-59e7332b4326"
version = "0.5.11"

    [deps.GeometryBasics.extensions]
    ExtentsExt = "Extents"
    GeometryBasicsGeoInterfaceExt = "GeoInterface"
    IntervalSetsExt = "IntervalSets"

    [deps.GeometryBasics.weakdeps]
    Extents = "411431e0-e8b7-467b-b5e0-f676ba4f2910"
    GeoInterface = "cf35fbd7-0cd7-5166-be24-54bfbe79505f"
    IntervalSets = "8197267c-284f-5f27-9208-e0e47529a953"

[[deps.GettextRuntime_jll]]
deps = ["Artifacts", "CompilerSupportLibraries_jll", "JLLWrappers", "Libdl", "Libiconv_jll"]
git-tree-sha1 = "45288942190db7c5f760f59c04495064eedf9340"
uuid = "b0724c58-0f36-5564-988d-3bb0596ebc4a"
version = "0.22.4+0"

[[deps.Giflib_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl"]
git-tree-sha1 = "6570366d757b50fabae9f4315ad74d2e40c0560a"
uuid = "59f7168a-df46-5410-90c8-f2779963d0ec"
version = "5.2.3+0"

[[deps.Glib_jll]]
deps = ["Artifacts", "GettextRuntime_jll", "JLLWrappers", "Libdl", "Libffi_jll", "Libiconv_jll", "Libmount_jll", "PCRE2_jll", "Zlib_jll"]
git-tree-sha1 = "24f6def62397474a297bfcec22384101609142ed"
uuid = "7746bdde-850d-59dc-9ae8-88ece973131d"
version = "2.86.3+0"

[[deps.Graphics]]
deps = ["Colors", "LinearAlgebra", "NaNMath"]
git-tree-sha1 = "a641238db938fff9b2f60d08ed9030387daf428c"
uuid = "a2bd30eb-e257-5431-a919-1863eab51364"
version = "1.1.3"

[[deps.Graphite2_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl"]
git-tree-sha1 = "69ffb934a5c5b7e086a0b4fee3427db2556fba6e"
uuid = "3b182d85-2403-5c21-9c21-1e1f0cc25472"
version = "1.3.16+0"

[[deps.GridLayoutBase]]
deps = ["GeometryBasics", "InteractiveUtils", "Observables"]
git-tree-sha1 = "93d5c27c8de51687a2c70ec0716e6e76f298416f"
uuid = "3955a311-db13-416c-9275-1d80ed98e5e9"
version = "0.11.2"

[[deps.HarfBuzz_jll]]
deps = ["Artifacts", "Cairo_jll", "Fontconfig_jll", "FreeType2_jll", "Glib_jll", "Graphite2_jll", "JLLWrappers", "Libdl", "Libffi_jll"]
git-tree-sha1 = "f923f9a774fcf3f5cb761bfa43aeadd689714813"
uuid = "2e76f6c2-a576-52d4-95c1-20adfe4de566"
version = "8.5.1+0"

[[deps.HypergeometricFunctions]]
deps = ["LinearAlgebra", "OpenLibm_jll", "SpecialFunctions"]
git-tree-sha1 = "68c173f4f449de5b438ee67ed0c9c748dc31a2ec"
uuid = "34004b35-14d8-5ef3-9330-4cdb6864b03a"
version = "0.3.28"

[[deps.Hyperscript]]
deps = ["Test"]
git-tree-sha1 = "179267cfa5e712760cd43dcae385d7ea90cc25a4"
uuid = "47d2ed2b-36de-50cf-bf87-49c2cf4b8b91"
version = "0.0.5"

[[deps.HypertextLiteral]]
deps = ["Tricks"]
git-tree-sha1 = "d1a86724f81bcd184a38fd284ce183ec067d71a0"
uuid = "ac1192a8-f4b3-4bfe-ba22-af5b92cd3ab2"
version = "1.0.0"

[[deps.IOCapture]]
deps = ["Logging", "Random"]
git-tree-sha1 = "0ee181ec08df7d7c911901ea38baf16f755114dc"
uuid = "b5f81e59-6552-4d32-b1f0-c071b021bf89"
version = "1.0.0"

[[deps.ImageAxes]]
deps = ["AxisArrays", "ImageBase", "ImageCore", "Reexport", "SimpleTraits"]
git-tree-sha1 = "e12629406c6c4442539436581041d372d69c55ba"
uuid = "2803e5a7-5153-5ecf-9a86-9b4c37f5f5ac"
version = "0.6.12"

[[deps.ImageBase]]
deps = ["ImageCore", "Reexport"]
git-tree-sha1 = "eb49b82c172811fd2c86759fa0553a2221feb909"
uuid = "c817782e-172a-44cc-b673-b171935fbb9e"
version = "0.1.7"

[[deps.ImageCore]]
deps = ["ColorVectorSpace", "Colors", "FixedPointNumbers", "MappedArrays", "MosaicViews", "OffsetArrays", "PaddedViews", "PrecompileTools", "Reexport"]
git-tree-sha1 = "8c193230235bbcee22c8066b0374f63b5683c2d3"
uuid = "a09fc81d-aa75-5fe9-8630-4744c3626534"
version = "0.10.5"

[[deps.ImageIO]]
deps = ["FileIO", "IndirectArrays", "JpegTurbo", "LazyModules", "Netpbm", "OpenEXR", "PNGFiles", "QOI", "Sixel", "TiffImages", "UUIDs", "WebP"]
git-tree-sha1 = "696144904b76e1ca433b886b4e7edd067d76cbf7"
uuid = "82e4d734-157c-48bb-816b-45c225c6df19"
version = "0.6.9"

[[deps.ImageMetadata]]
deps = ["AxisArrays", "ImageAxes", "ImageBase", "ImageCore"]
git-tree-sha1 = "2a81c3897be6fbcde0802a0ebe6796d0562f63ec"
uuid = "bc367c6b-8a6b-528e-b4bd-a4b897500b49"
version = "0.9.10"

[[deps.Imath_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl"]
git-tree-sha1 = "dcc8d0cd653e55213df9b75ebc6fe4a8d3254c65"
uuid = "905a6f67-0a94-5f89-b386-d35d92009cd1"
version = "3.2.2+0"

[[deps.IndirectArrays]]
git-tree-sha1 = "012e604e1c7458645cb8b436f8fba789a51b257f"
uuid = "9b13fd28-a010-5f03-acff-a1bbcff69959"
version = "1.0.0"

[[deps.Inflate]]
git-tree-sha1 = "d1b1b796e47d94588b3757fe84fbf65a5ec4a80d"
uuid = "d25df0c9-e2be-5dd7-82c8-3ad0b3e990b9"
version = "0.1.5"

[[deps.InlineStrings]]
git-tree-sha1 = "8f3d257792a522b4601c24a577954b0a8cd7334d"
uuid = "842dd82b-1e85-43dc-bf29-5d0ee9dffc48"
version = "1.4.5"

    [deps.InlineStrings.extensions]
    ArrowTypesExt = "ArrowTypes"
    ParsersExt = "Parsers"

    [deps.InlineStrings.weakdeps]
    ArrowTypes = "31f734f8-188a-4ce0-8406-c8a06bd891cd"
    Parsers = "69de0a69-1ddd-5017-9359-2bf0b02dc9f0"

[[deps.IntegerMathUtils]]
git-tree-sha1 = "4c1acff2dc6b6967e7e750633c50bc3b8d83e617"
uuid = "18e54dd8-cb9d-406c-a71d-865a43cbb235"
version = "0.1.3"

[[deps.InteractiveUtils]]
deps = ["Markdown"]
uuid = "b77e0a4c-d291-57a0-90e8-8db25a27a240"
version = "1.11.0"

[[deps.Interpolations]]
deps = ["Adapt", "AxisAlgorithms", "ChainRulesCore", "LinearAlgebra", "OffsetArrays", "Random", "Ratios", "SharedArrays", "SparseArrays", "StaticArrays", "WoodburyMatrices"]
git-tree-sha1 = "48922d06068130f87e43edef52382e6a94305ae6"
uuid = "a98d9a8b-a2ab-59e6-89dd-64a1c18fca59"
version = "0.16.3"

    [deps.Interpolations.extensions]
    InterpolationsForwardDiffExt = "ForwardDiff"
    InterpolationsUnitfulExt = "Unitful"

    [deps.Interpolations.weakdeps]
    ForwardDiff = "f6369f11-7733-5829-9624-2563aa707210"
    Unitful = "1986cc42-f94f-5a68-af5c-568840ba703d"

[[deps.IntervalArithmetic]]
deps = ["CRlibm", "CoreMath", "MacroTools", "OpenBLASConsistentFPCSR_jll", "Printf", "Random", "RoundingEmulator"]
git-tree-sha1 = "921d7e91687e15a2c7c269c226960491fc041832"
uuid = "d1acc4aa-44c8-5952-acd4-ba5d80a2a253"
version = "1.0.9"

    [deps.IntervalArithmetic.extensions]
    IntervalArithmeticArblibExt = "Arblib"
    IntervalArithmeticDiffRulesExt = "DiffRules"
    IntervalArithmeticForwardDiffExt = "ForwardDiff"
    IntervalArithmeticIntervalSetsExt = "IntervalSets"
    IntervalArithmeticIrrationalConstantsExt = "IrrationalConstants"
    IntervalArithmeticLinearAlgebraExt = "LinearAlgebra"
    IntervalArithmeticRecipesBaseExt = "RecipesBase"
    IntervalArithmeticSparseArraysExt = "SparseArrays"

    [deps.IntervalArithmetic.weakdeps]
    Arblib = "fb37089c-8514-4489-9461-98f9c8763369"
    DiffRules = "b552c78f-8df3-52c6-915a-8e097449b14b"
    ForwardDiff = "f6369f11-7733-5829-9624-2563aa707210"
    IntervalSets = "8197267c-284f-5f27-9208-e0e47529a953"
    IrrationalConstants = "92d709cd-6900-40b7-9082-c6be49f344b6"
    LinearAlgebra = "37e2e46d-f89d-539d-b4ee-838fcccc9c8e"
    RecipesBase = "3cdcf5f2-1ef4-517c-9805-6587b60abb01"
    SparseArrays = "2f01184e-e22b-5df5-ae63-d93ebab69eaf"

[[deps.IntervalSets]]
git-tree-sha1 = "79d6bd28c8d9bccc2229784f1bd637689b256377"
uuid = "8197267c-284f-5f27-9208-e0e47529a953"
version = "0.7.14"

    [deps.IntervalSets.extensions]
    IntervalSetsRandomExt = "Random"
    IntervalSetsRecipesBaseExt = "RecipesBase"
    IntervalSetsStatisticsExt = "Statistics"

    [deps.IntervalSets.weakdeps]
    Random = "9a3f8284-a2c9-5f02-9a11-845980a1fd5c"
    RecipesBase = "3cdcf5f2-1ef4-517c-9805-6587b60abb01"
    Statistics = "10745b16-79ce-11e8-11f9-7d13ad32a3b2"

[[deps.InverseFunctions]]
git-tree-sha1 = "a779299d77cd080bf77b97535acecd73e1c5e5cb"
uuid = "3587e190-3f89-42d0-90ee-14403ec27112"
version = "0.1.17"
weakdeps = ["Dates", "Test"]

    [deps.InverseFunctions.extensions]
    InverseFunctionsDatesExt = "Dates"
    InverseFunctionsTestExt = "Test"

[[deps.InvertedIndices]]
git-tree-sha1 = "6da3c4316095de0f5ee2ebd875df8721e7e0bdbe"
uuid = "41ab1584-1d38-5bbf-9106-f11c6c58b48f"
version = "1.3.1"

[[deps.IrrationalConstants]]
git-tree-sha1 = "b2d91fe939cae05960e760110b328288867b5758"
uuid = "92d709cd-6900-40b7-9082-c6be49f344b6"
version = "0.2.6"

[[deps.Isoband]]
deps = ["isoband_jll"]
git-tree-sha1 = "f9b6d97355599074dc867318950adaa6f9946137"
uuid = "f1662d9f-8043-43de-a69a-05efc1cc6ff4"
version = "0.1.1"

[[deps.IterTools]]
git-tree-sha1 = "42d5f897009e7ff2cf88db414a389e5ed1bdd023"
uuid = "c8e1da08-722c-5040-9ed9-7db0dc04731e"
version = "1.10.0"

[[deps.IteratorInterfaceExtensions]]
git-tree-sha1 = "a3f24677c21f5bbe9d2a714f95dcd58337fb2856"
uuid = "82899510-4779-5014-852e-03e436cf321d"
version = "1.0.0"

[[deps.JLLWrappers]]
deps = ["Artifacts", "Preferences"]
git-tree-sha1 = "7204148362dafe5fe6a273f855b8ccbe4df8173e"
uuid = "692b3bcd-3c85-4b1f-b108-f13ce0eb3210"
version = "1.8.0"

[[deps.JSON]]
deps = ["Dates", "Logging", "Parsers", "PrecompileTools", "StructUtils", "UUIDs", "Unicode"]
git-tree-sha1 = "c89d196f5ffb64bfbf80985b699ea913b0d2c211"
uuid = "682c06a0-de6a-54ab-a142-c8b1cf79cde6"
version = "1.6.1"

    [deps.JSON.extensions]
    JSONArrowExt = ["ArrowTypes"]

    [deps.JSON.weakdeps]
    ArrowTypes = "31f734f8-188a-4ce0-8406-c8a06bd891cd"

[[deps.JpegTurbo]]
deps = ["CEnum", "FileIO", "ImageCore", "JpegTurbo_jll", "TOML"]
git-tree-sha1 = "9496de8fb52c224a2e3f9ff403947674517317d9"
uuid = "b835a17e-a41a-41e7-81f0-2f016b05efe0"
version = "0.1.6"

[[deps.JpegTurbo_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl"]
git-tree-sha1 = "c0c9b76f3520863909825cbecdef58cd63de705a"
uuid = "aacddb02-875f-59d6-b918-886e6ef4fbf8"
version = "3.1.5+0"

[[deps.JuliaSyntaxHighlighting]]
deps = ["StyledStrings"]
uuid = "ac6e5ff7-fb65-4e79-a425-ec3bc9c03011"
version = "1.12.0"

[[deps.KernelDensity]]
deps = ["Distributions", "DocStringExtensions", "FFTA", "Interpolations", "StatsBase"]
git-tree-sha1 = "9eda8292dd3268b3b7ec9df21bbfac24e177ec52"
uuid = "5ab0869b-81aa-558d-bb23-cbf5423bbe9b"
version = "0.6.12"

[[deps.LAME_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl"]
git-tree-sha1 = "059aabebaa7c82ccb853dd4a0ee9d17796f7e1bc"
uuid = "c1c5ebd0-6772-5130-a774-d5fcae4a789d"
version = "3.100.3+0"

[[deps.LERC_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl"]
git-tree-sha1 = "17b94ecafcfa45e8360a4fc9ca6b583b049e4e37"
uuid = "88015f11-f218-50d7-93a8-a6af411a945d"
version = "4.1.0+0"

[[deps.LLVMOpenMP_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl"]
git-tree-sha1 = "eb62a3deb62fc6d8822c0c4bef73e4412419c5d8"
uuid = "1d63c593-3942-5779-bab2-d838dc0a180e"
version = "18.1.8+0"

[[deps.LaTeXStrings]]
git-tree-sha1 = "dda21b8cbd6a6c40d9d02a73230f9d70fed6918c"
uuid = "b964fa9f-0449-5b57-a5c2-d3ea65f4040f"
version = "1.4.0"

[[deps.LazyModules]]
git-tree-sha1 = "a560dd966b386ac9ae60bdd3a3d3a326062d3c3e"
uuid = "8cdb02fc-e678-4876-92c5-9defec4f444e"
version = "0.3.1"

[[deps.LibCURL]]
deps = ["LibCURL_jll", "MozillaCACerts_jll"]
uuid = "b27032c2-a3e7-50c8-80cd-2d36dbcbfd21"
version = "0.6.4"

[[deps.LibCURL_jll]]
deps = ["Artifacts", "LibSSH2_jll", "Libdl", "OpenSSL_jll", "Zlib_jll", "nghttp2_jll"]
uuid = "deac9b47-8bc7-5906-a0fe-35ac56dc84c0"
version = "8.15.0+0"

[[deps.LibGit2]]
deps = ["LibGit2_jll", "NetworkOptions", "Printf", "SHA"]
uuid = "76f85450-5226-5b5a-8eaa-529ad045b433"
version = "1.11.0"

[[deps.LibGit2_jll]]
deps = ["Artifacts", "LibSSH2_jll", "Libdl", "OpenSSL_jll"]
uuid = "e37daf67-58a4-590a-8e99-b0245dd2ffc5"
version = "1.9.0+0"

[[deps.LibSSH2_jll]]
deps = ["Artifacts", "Libdl", "OpenSSL_jll"]
uuid = "29816b5a-b9ab-546f-933c-edad1886dfa8"
version = "1.11.3+1"

[[deps.Libdl]]
uuid = "8f399da3-3557-5675-b5ff-fb832c97cbdb"
version = "1.11.0"

[[deps.Libffi_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl"]
git-tree-sha1 = "c8da7e6a91781c41a863611c7e966098d783c57a"
uuid = "e9f186c6-92d2-5b65-8a66-fee21dc1b490"
version = "3.4.7+0"

[[deps.Libglvnd_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl", "Xorg_libX11_jll", "Xorg_libXext_jll"]
git-tree-sha1 = "d36c21b9e7c172a44a10484125024495e2625ac0"
uuid = "7e76a0d4-f3c7-5321-8279-8d96eeed0f29"
version = "1.7.1+1"

[[deps.Libiconv_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl"]
git-tree-sha1 = "be484f5c92fad0bd8acfef35fe017900b0b73809"
uuid = "94ce4f54-9a6c-5748-9c1c-f9c7231a4531"
version = "1.18.0+0"

[[deps.Libmount_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl"]
git-tree-sha1 = "cc3ad4faf30015a3e8094c9b5b7f19e85bdf2386"
uuid = "4b2f31a3-9ecc-558c-b454-b3730dcb73e9"
version = "2.42.0+0"

[[deps.Libtiff_jll]]
deps = ["Artifacts", "JLLWrappers", "JpegTurbo_jll", "LERC_jll", "Libdl", "XZ_jll", "Zlib_jll", "Zstd_jll"]
git-tree-sha1 = "f04133fe05eff1667d2054c53d59f9122383fe05"
uuid = "89763e89-9b03-5906-acba-b20f662cd828"
version = "4.7.2+0"

[[deps.Libuuid_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl"]
git-tree-sha1 = "d620582b1f0cbe2c72dd1d5bd195a9ce73370ab1"
uuid = "38a345b3-de98-5d2b-a5d3-14cd9215e700"
version = "2.42.0+0"

[[deps.LinearAlgebra]]
deps = ["Libdl", "OpenBLAS_jll", "libblastrampoline_jll"]
uuid = "37e2e46d-f89d-539d-b4ee-838fcccc9c8e"
version = "1.12.0"

[[deps.LogExpFunctions]]
deps = ["DocStringExtensions", "IrrationalConstants", "LinearAlgebra"]
git-tree-sha1 = "13ca9e2586b89836fd20cccf56e57e2b9ae7f38f"
uuid = "2ab3a3ac-af41-5b50-aa03-7779005ae688"
version = "0.3.29"

    [deps.LogExpFunctions.extensions]
    LogExpFunctionsChainRulesCoreExt = "ChainRulesCore"
    LogExpFunctionsChangesOfVariablesExt = "ChangesOfVariables"
    LogExpFunctionsInverseFunctionsExt = "InverseFunctions"

    [deps.LogExpFunctions.weakdeps]
    ChainRulesCore = "d360d2e6-b24c-11e9-a2a3-2a2ae2dbcce4"
    ChangesOfVariables = "9e997f8a-9a97-42d5-a9f1-ce6bfc15e2c0"
    InverseFunctions = "3587e190-3f89-42d0-90ee-14403ec27112"

[[deps.Logging]]
uuid = "56ddb016-857b-54e1-b83d-db4d58db5568"
version = "1.11.0"

[[deps.MIMEs]]
git-tree-sha1 = "c64d943587f7187e751162b3b84445bbbd79f691"
uuid = "6c6e2e6c-3030-632d-7369-2d6c69616d65"
version = "1.1.0"

[[deps.MacroTools]]
git-tree-sha1 = "1e0228a030642014fe5cfe68c2c0a818f9e3f522"
uuid = "1914dd2f-81c6-5fcd-8719-6d5c9610ff09"
version = "0.5.16"

[[deps.Makie]]
deps = ["Animations", "Base64", "CRC32c", "ColorBrewer", "ColorSchemes", "ColorTypes", "Colors", "ComputePipeline", "Contour", "Dates", "DelaunayTriangulation", "Distributions", "DocStringExtensions", "Downloads", "FFMPEG_jll", "FileIO", "FilePaths", "FixedPointNumbers", "Format", "FreeType", "FreeTypeAbstraction", "GeometryBasics", "GridLayoutBase", "ImageBase", "ImageIO", "InteractiveUtils", "Interpolations", "IntervalSets", "InverseFunctions", "Isoband", "KernelDensity", "LaTeXStrings", "LinearAlgebra", "MacroTools", "Markdown", "MathTeXEngine", "Observables", "OffsetArrays", "PNGFiles", "Packing", "Pkg", "PlotUtils", "PolygonOps", "PrecompileTools", "Printf", "REPL", "Random", "RelocatableFolders", "Scratch", "ShaderAbstractions", "SignedDistanceFields", "SparseArrays", "Statistics", "StatsBase", "StatsFuns", "StructArrays", "TriplotBase", "UnicodeFun", "Unitful"]
git-tree-sha1 = "1cdb9a8ca42229d1ff880ce85e9b31ef2291bce3"
uuid = "ee78f7c6-11fb-53f2-987a-cfe4a2b5a57a"
version = "0.24.11"

    [deps.Makie.extensions]
    MakieDynamicQuantitiesExt = "DynamicQuantities"

    [deps.Makie.weakdeps]
    DynamicQuantities = "06fc5a27-2a28-4c7c-a15d-362465fb6821"

[[deps.MappedArrays]]
git-tree-sha1 = "0ee4497a4e80dbd29c058fcee6493f5219556f40"
uuid = "dbb5928d-eab1-5f90-85c2-b9b0edb7c900"
version = "0.4.3"

[[deps.Markdown]]
deps = ["Base64", "JuliaSyntaxHighlighting", "StyledStrings"]
uuid = "d6f4376e-aef5-505a-96c1-9c027394607a"
version = "1.11.0"

[[deps.MathTeXEngine]]
deps = ["AbstractTrees", "Automa", "DataStructures", "FreeTypeAbstraction", "GeometryBasics", "LaTeXStrings", "REPL", "RelocatableFolders", "UnicodeFun"]
git-tree-sha1 = "aa1078778be5a8e5259ff04fbc3d258b3e78d464"
uuid = "0a4f8689-d25c-4efe-a92b-7142dfc1aa53"
version = "0.6.9"

[[deps.Missings]]
deps = ["DataAPI"]
git-tree-sha1 = "ec4f7fbeab05d7747bdf98eb74d130a2a2ed298d"
uuid = "e1d29d7a-bbdc-5cf2-9ac0-f12de2c33e28"
version = "1.2.0"

[[deps.Mmap]]
uuid = "a63ad114-7e13-5084-954f-fe012c677804"
version = "1.11.0"

[[deps.MosaicViews]]
deps = ["MappedArrays", "OffsetArrays", "PaddedViews", "StackViews"]
git-tree-sha1 = "7b86a5d4d70a9f5cdf2dacb3cbe6d251d1a61dbe"
uuid = "e94cdb99-869f-56ef-bcf0-1ae2bcbe0389"
version = "0.3.4"

[[deps.MozillaCACerts_jll]]
uuid = "14a3606d-f60d-562e-9121-12d972cd8159"
version = "2025.11.4"

[[deps.MuladdMacro]]
git-tree-sha1 = "cac9cc5499c25554cba55cd3c30543cff5ca4fab"
uuid = "46d2c3a1-f734-5fdb-9937-b9b9aeba4221"
version = "0.2.4"

[[deps.NaNMath]]
deps = ["OpenLibm_jll"]
git-tree-sha1 = "dbd2e8cd2c1c27f0b584f6661b4309609c5a685e"
uuid = "77ba4419-2d1f-58cd-9bb1-8ffee604a2e3"
version = "1.1.4"

[[deps.Netpbm]]
deps = ["FileIO", "ImageCore", "ImageMetadata"]
git-tree-sha1 = "d92b107dbb887293622df7697a2223f9f8176fcd"
uuid = "f09324ee-3d7c-5217-9330-fc30815ba969"
version = "1.1.1"

[[deps.NetworkOptions]]
uuid = "ca575930-c2e3-43a9-ace4-1e988b2c1908"
version = "1.3.0"

[[deps.Observables]]
git-tree-sha1 = "7438a59546cf62428fc9d1bc94729146d37a7225"
uuid = "510215fc-4207-5dde-b226-833fc4488ee2"
version = "0.5.5"

[[deps.OffsetArrays]]
git-tree-sha1 = "117432e406b5c023f665fa73dc26e79ec3630151"
uuid = "6fe1bfb0-de20-5000-8ca7-80f57d26f881"
version = "1.17.0"
weakdeps = ["Adapt"]

    [deps.OffsetArrays.extensions]
    OffsetArraysAdaptExt = "Adapt"

[[deps.Ogg_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl"]
git-tree-sha1 = "b6aa4566bb7ae78498a5e68943863fa8b5231b59"
uuid = "e7412a2a-1a6e-54c0-be00-318e2571c051"
version = "1.3.6+0"

[[deps.OpenBLASConsistentFPCSR_jll]]
deps = ["Artifacts", "CompilerSupportLibraries_jll", "JLLWrappers", "Libdl"]
git-tree-sha1 = "3287ec88df50429a934ebc6cf14606215e27b987"
uuid = "6cdc7f73-28fd-5e50-80fb-958a8875b1af"
version = "0.3.33+0"

[[deps.OpenBLAS_jll]]
deps = ["Artifacts", "CompilerSupportLibraries_jll", "Libdl"]
uuid = "4536629a-c528-5b80-bd46-f80d51c5b363"
version = "0.3.29+0"

[[deps.OpenEXR]]
deps = ["Colors", "FileIO", "OpenEXR_jll"]
git-tree-sha1 = "97db9e07fe2091882c765380ef58ec553074e9c7"
uuid = "52e1d378-f018-4a11-a4be-720524705ac7"
version = "0.3.3"

[[deps.OpenEXR_jll]]
deps = ["Artifacts", "Imath_jll", "JLLWrappers", "Libdl", "Zlib_jll"]
git-tree-sha1 = "4a33fd64a77949468187339d8b10c44a422082f1"
uuid = "18a262bb-aa17-5467-a713-aee519bc75cb"
version = "3.4.12+0"

[[deps.OpenLibm_jll]]
deps = ["Artifacts", "Libdl"]
uuid = "05823500-19ac-5b8b-9628-191a04bc5112"
version = "0.8.7+0"

[[deps.OpenSSL_jll]]
deps = ["Artifacts", "Libdl"]
uuid = "458c3c95-2e84-50aa-8efc-19380b2a3a95"
version = "3.5.4+0"

[[deps.OpenSpecFun_jll]]
deps = ["Artifacts", "CompilerSupportLibraries_jll", "JLLWrappers", "Libdl"]
git-tree-sha1 = "1346c9208249809840c91b26703912dff463d335"
uuid = "efe28fd5-8261-553b-a9e1-b2916fc3738e"
version = "0.5.6+0"

[[deps.Opus_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl"]
git-tree-sha1 = "e2bb57a313a74b8104064b7efd01406c0a50d2ff"
uuid = "91d4177d-7536-5919-b921-800302f37372"
version = "1.6.1+0"

[[deps.OrderedCollections]]
git-tree-sha1 = "94ba93778373a53bfd5a0caaf7d809c445292ff4"
uuid = "bac558e1-5e72-5ebc-8fee-abe8a469f55d"
version = "1.8.2"

[[deps.PCRE2_jll]]
deps = ["Artifacts", "Libdl"]
uuid = "efcefdf7-47ab-520b-bdef-62a2eaa19f15"
version = "10.44.0+1"

[[deps.PDMats]]
deps = ["LinearAlgebra", "SparseArrays", "SuiteSparse"]
git-tree-sha1 = "e4cff168707d441cd6bf3ff7e4832bdf34278e4a"
uuid = "90014a1f-27ba-587c-ab20-58faa44d9150"
version = "0.11.37"
weakdeps = ["StatsBase"]

    [deps.PDMats.extensions]
    StatsBaseExt = "StatsBase"

[[deps.PNGFiles]]
deps = ["Base64", "CEnum", "ImageCore", "IndirectArrays", "OffsetArrays", "libpng_jll"]
git-tree-sha1 = "32b657a0d57c310a1a172bfc8c8cf68c5e674323"
uuid = "f57f5aa1-a3ce-4bc8-8ab9-96f992907883"
version = "0.4.5"

[[deps.Packing]]
deps = ["GeometryBasics"]
git-tree-sha1 = "bc5bf2ea3d5351edf285a06b0016788a121ce92c"
uuid = "19eb6ba3-879d-56ad-ad62-d5c202156566"
version = "0.5.1"

[[deps.PaddedViews]]
deps = ["OffsetArrays"]
git-tree-sha1 = "0fac6313486baae819364c52b4f483450a9d793f"
uuid = "5432bcbf-9aad-5242-b902-cca2824c8663"
version = "0.5.12"

[[deps.Pango_jll]]
deps = ["Artifacts", "Cairo_jll", "Fontconfig_jll", "FreeType2_jll", "FriBidi_jll", "Glib_jll", "HarfBuzz_jll", "JLLWrappers", "Libdl"]
git-tree-sha1 = "58e5ed5e386e156bd93e86b305ebd21ac63d2d04"
uuid = "36c8627f-9965-5494-a995-c6b170f724f3"
version = "1.57.1+0"

[[deps.Parsers]]
deps = ["Dates", "PrecompileTools", "UUIDs"]
git-tree-sha1 = "32a4e09c5f29402573d673901778a0e03b0807b9"
uuid = "69de0a69-1ddd-5017-9359-2bf0b02dc9f0"
version = "2.8.6"

[[deps.Pixman_jll]]
deps = ["Artifacts", "CompilerSupportLibraries_jll", "JLLWrappers", "LLVMOpenMP_jll", "Libdl"]
git-tree-sha1 = "e4a6721aa89e62e5d4217c0b21bd714263779dda"
uuid = "30392449-352a-5448-841d-b1acce4e97dc"
version = "0.46.4+0"

[[deps.Pkg]]
deps = ["Artifacts", "Dates", "Downloads", "FileWatching", "LibGit2", "Libdl", "Logging", "Markdown", "Printf", "Random", "SHA", "TOML", "Tar", "UUIDs", "p7zip_jll"]
uuid = "44cfe95a-1eb2-52ea-b672-e2afdf69b78f"
version = "1.12.1"
weakdeps = ["REPL"]

    [deps.Pkg.extensions]
    REPLExt = "REPL"

[[deps.PkgVersion]]
deps = ["Pkg"]
git-tree-sha1 = "f9501cc0430a26bc3d156ae1b5b0c1b47af4d6da"
uuid = "eebad327-c553-4316-9ea0-9fa01ccd7688"
version = "0.3.3"

[[deps.PlotUtils]]
deps = ["ColorSchemes", "Colors", "Dates", "PrecompileTools", "Printf", "Random", "Reexport", "StableRNGs", "Statistics"]
git-tree-sha1 = "26ca162858917496748aad52bb5d3be4d26a228a"
uuid = "995b91a9-d308-5afd-9ec6-746e21dbc043"
version = "1.4.4"

[[deps.PlutoUI]]
deps = ["AbstractPlutoDingetjes", "Base64", "ColorTypes", "Dates", "Downloads", "FixedPointNumbers", "Hyperscript", "HypertextLiteral", "IOCapture", "InteractiveUtils", "Logging", "MIMEs", "Markdown", "Random", "Reexport", "URIs", "UUIDs"]
git-tree-sha1 = "e189d0623e7ce9c37389bac17e80aac3b0302e75"
uuid = "7f904dfe-b85e-4ff6-b463-dae2292396a8"
version = "0.7.83"

[[deps.PolygonOps]]
git-tree-sha1 = "77b3d3605fc1cd0b42d95eba87dfcd2bf67d5ff6"
uuid = "647866c9-e3ac-4575-94e7-e3d426903924"
version = "0.1.2"

[[deps.PooledArrays]]
deps = ["DataAPI", "Future"]
git-tree-sha1 = "36d8b4b899628fb92c2749eb488d884a926614d3"
uuid = "2dfb63ee-cc39-5dd5-95bd-886bf059d720"
version = "1.4.3"

[[deps.PrecompileTools]]
deps = ["Preferences"]
git-tree-sha1 = "edbeefc7a4889f528644251bdb5fc9ab5348bc2c"
uuid = "aea7be01-6a6a-4083-8856-8a6e6704d82a"
version = "1.3.4"

[[deps.Preferences]]
deps = ["TOML"]
git-tree-sha1 = "8b770b60760d4451834fe79dd483e318eee709c4"
uuid = "21216c6a-2e73-6563-6e65-726566657250"
version = "1.5.2"

[[deps.PrettyTables]]
deps = ["Crayons", "LaTeXStrings", "Markdown", "PrecompileTools", "Printf", "REPL", "Reexport", "StringManipulation", "Tables"]
git-tree-sha1 = "624de6279ab7d94fc9f672f0068107eb6619732c"
uuid = "08abe8d2-0d0c-5749-adfa-8a2ac140af0d"
version = "3.3.2"

    [deps.PrettyTables.extensions]
    PrettyTablesTypstryExt = "Typstry"

    [deps.PrettyTables.weakdeps]
    Typstry = "f0ed7684-a786-439e-b1e3-3b82803b501e"

[[deps.Primes]]
deps = ["IntegerMathUtils"]
git-tree-sha1 = "25cdd1d20cd005b52fc12cb6be3f75faaf59bb9b"
uuid = "27ebfcd6-29c5-5fa9-bf4b-fb8fc14df3ae"
version = "0.5.7"

[[deps.Printf]]
deps = ["Unicode"]
uuid = "de0858da-6303-5e67-8744-51eddeeeb8d7"
version = "1.11.0"

[[deps.ProgressMeter]]
deps = ["Distributed", "Printf"]
git-tree-sha1 = "fbb92c6c56b34e1a2c4c36058f68f332bec840e7"
uuid = "92933f4c-e287-5a05-a399-4b506db050ca"
version = "1.11.0"

[[deps.PtrArrays]]
git-tree-sha1 = "4fbbafbc6251b883f4d2705356f3641f3652a7fe"
uuid = "43287f4e-b6f4-7ad1-bb20-aadabca52c3d"
version = "1.4.0"

[[deps.QOI]]
deps = ["ColorTypes", "FileIO", "FixedPointNumbers"]
git-tree-sha1 = "472daaa816895cb7aee81658d4e7aec901fa1106"
uuid = "4b34888f-f399-49d4-9bb3-47ed5cae4e65"
version = "1.0.2"

[[deps.QuadGK]]
deps = ["DataStructures", "LinearAlgebra"]
git-tree-sha1 = "5e8e8b0ab68215d7a2b14b9921a946fee794749e"
uuid = "1fd47b50-473d-5c70-9696-f719f8f3bcdc"
version = "2.11.3"

    [deps.QuadGK.extensions]
    QuadGKEnzymeExt = "Enzyme"

    [deps.QuadGK.weakdeps]
    Enzyme = "7da242da-08ed-463a-9acd-ee780be4f1d9"

[[deps.REPL]]
deps = ["InteractiveUtils", "JuliaSyntaxHighlighting", "Markdown", "Sockets", "StyledStrings", "Unicode"]
uuid = "3fa0cd96-eef1-5676-8a61-b3b8758bbffb"
version = "1.11.0"

[[deps.Random]]
deps = ["SHA"]
uuid = "9a3f8284-a2c9-5f02-9a11-845980a1fd5c"
version = "1.11.0"

[[deps.RangeArrays]]
git-tree-sha1 = "b9039e93773ddcfc828f12aadf7115b4b4d225f5"
uuid = "b3c3ace0-ae52-54e7-9d0b-2c1406fd6b9d"
version = "0.3.2"

[[deps.Ratios]]
deps = ["Requires"]
git-tree-sha1 = "1342a47bf3260ee108163042310d26f2be5ec90b"
uuid = "c84ed2f1-dad5-54f0-aa8e-dbefe2724439"
version = "0.4.5"
weakdeps = ["FixedPointNumbers"]

    [deps.Ratios.extensions]
    RatiosFixedPointNumbersExt = "FixedPointNumbers"

[[deps.Reexport]]
git-tree-sha1 = "45e428421666073eab6f2da5c9d310d99bb12f9b"
uuid = "189a3867-3050-52da-a836-e630ba90ab69"
version = "1.2.2"

[[deps.RelocatableFolders]]
deps = ["SHA", "Scratch"]
git-tree-sha1 = "ffdaf70d81cf6ff22c2b6e733c900c3321cab864"
uuid = "05181044-ff0b-4ac5-8273-598c1e38db00"
version = "1.0.1"

[[deps.Requires]]
deps = ["UUIDs"]
git-tree-sha1 = "62389eeff14780bfe55195b7204c0d8738436d64"
uuid = "ae029012-a4dd-5104-9daa-d747884805df"
version = "1.3.1"

[[deps.Rmath]]
deps = ["Random", "Rmath_jll"]
git-tree-sha1 = "5b3d50eb374cea306873b371d3f8d3915a018f0b"
uuid = "79098fc4-a85e-5d69-aa6a-4863f24498fa"
version = "0.9.0"

[[deps.Rmath_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl"]
git-tree-sha1 = "58cdd8fb2201a6267e1db87ff148dd6c1dbd8ad8"
uuid = "f50d1b31-88e8-58de-be2c-1cc44531875f"
version = "0.5.1+0"

[[deps.RoundingEmulator]]
git-tree-sha1 = "40b9edad2e5287e05bd413a38f61a8ff55b9557b"
uuid = "5eaf0fd0-dfba-4ccb-bf02-d820a40db705"
version = "0.2.1"

[[deps.SHA]]
uuid = "ea8e919c-243c-51af-8825-aaa63cd721ce"
version = "0.7.0"

[[deps.SIMD]]
deps = ["PrecompileTools"]
git-tree-sha1 = "e24dc23107d426a096d3eae6c165b921e74c18e4"
uuid = "fdea26ae-647d-5447-a871-4b548cad5224"
version = "3.7.2"

[[deps.Scratch]]
deps = ["Dates"]
git-tree-sha1 = "9b81b8393e50b7d4e6d0a9f14e192294d3b7c109"
uuid = "6c6a2e73-6563-6170-7368-637461726353"
version = "1.3.0"

[[deps.SentinelArrays]]
deps = ["Dates", "Random"]
git-tree-sha1 = "084c47c7c5ce5cfecefa0a98dff69eb3646b5a80"
uuid = "91c51154-3ec4-41a3-a24f-3f23e20d615c"
version = "1.4.10"

[[deps.Serialization]]
uuid = "9e88b42a-f829-5b0c-bbe9-9e923198166b"
version = "1.11.0"

[[deps.ShaderAbstractions]]
deps = ["ColorTypes", "FixedPointNumbers", "GeometryBasics", "LinearAlgebra", "Observables", "StaticArrays"]
git-tree-sha1 = "818554664a2e01fc3784becb2eb3a82326a604b6"
uuid = "65257c39-d410-5151-9873-9b3e5be5013e"
version = "0.5.0"

[[deps.SharedArrays]]
deps = ["Distributed", "Mmap", "Random", "Serialization"]
uuid = "1a1011a3-84de-559e-8e89-a11a2f7dc383"
version = "1.11.0"

[[deps.SignedDistanceFields]]
deps = ["Statistics"]
git-tree-sha1 = "3949ad92e1c9d2ff0cd4a1317d5ecbba682f4b92"
uuid = "73760f76-fbc4-59ce-8f25-708e95d2df96"
version = "0.4.1"

[[deps.SimpleTraits]]
deps = ["InteractiveUtils", "MacroTools"]
git-tree-sha1 = "7ddb0b49c109481b046972c0e4ab02b2127d6a75"
uuid = "699a6c99-e7fa-54fc-8d76-47d257e15c1d"
version = "0.9.6"

[[deps.Sixel]]
deps = ["Dates", "FileIO", "ImageCore", "IndirectArrays", "OffsetArrays", "REPL", "libsixel_jll"]
git-tree-sha1 = "0494aed9501e7fb65daba895fb7fd57cc38bc743"
uuid = "45858cf5-a6b0-47a3-bbea-62219f50df47"
version = "0.1.5"

[[deps.Sockets]]
uuid = "6462fe0b-24de-5631-8697-dd941f90decc"
version = "1.11.0"

[[deps.SortingAlgorithms]]
deps = ["DataStructures"]
git-tree-sha1 = "64d974c2e6fdf07f8155b5b2ca2ffa9069b608d9"
uuid = "a2af1166-a08f-5f64-846c-94a0d3cef48c"
version = "1.2.2"

[[deps.SparseArrays]]
deps = ["Libdl", "LinearAlgebra", "Random", "Serialization", "SuiteSparse_jll"]
uuid = "2f01184e-e22b-5df5-ae63-d93ebab69eaf"
version = "1.12.0"

[[deps.SpecialFunctions]]
deps = ["IrrationalConstants", "LogExpFunctions", "OpenLibm_jll", "OpenSpecFun_jll"]
git-tree-sha1 = "6547cbdd8ce32efba0d21c5a40fa96d1a3548f9f"
uuid = "276daf66-3868-5448-9aa4-cd146d93841b"
version = "2.8.0"
weakdeps = ["ChainRulesCore"]

    [deps.SpecialFunctions.extensions]
    SpecialFunctionsChainRulesCoreExt = "ChainRulesCore"

[[deps.StableRNGs]]
deps = ["Random"]
git-tree-sha1 = "4f96c596b8c8258cc7d3b19797854d368f243ddc"
uuid = "860ef19b-820b-49d6-a774-d7a799459cd3"
version = "1.0.4"

[[deps.StackViews]]
deps = ["OffsetArrays"]
git-tree-sha1 = "be1cf4eb0ac528d96f5115b4ed80c26a8d8ae621"
uuid = "cae243ae-269e-4f55-b966-ac2d0dc13c15"
version = "0.1.2"

[[deps.StaticArrays]]
deps = ["LinearAlgebra", "PrecompileTools", "Random", "StaticArraysCore"]
git-tree-sha1 = "246a8bb2e6667f832eea063c3a56aef96429a3db"
uuid = "90137ffa-7385-5640-81b9-e52037218182"
version = "1.9.18"
weakdeps = ["ChainRulesCore", "Statistics"]

    [deps.StaticArrays.extensions]
    StaticArraysChainRulesCoreExt = "ChainRulesCore"
    StaticArraysStatisticsExt = "Statistics"

[[deps.StaticArraysCore]]
git-tree-sha1 = "6ab403037779dae8c514bad259f32a447262455a"
uuid = "1e83bf80-4336-4d27-bf5d-d5a4f845583c"
version = "1.4.4"

[[deps.Statistics]]
deps = ["LinearAlgebra"]
git-tree-sha1 = "ae3bb1eb3bba077cd276bc5cfc337cc65c3075c0"
uuid = "10745b16-79ce-11e8-11f9-7d13ad32a3b2"
version = "1.11.1"
weakdeps = ["SparseArrays"]

    [deps.Statistics.extensions]
    SparseArraysExt = ["SparseArrays"]

[[deps.StatsAPI]]
deps = ["LinearAlgebra"]
git-tree-sha1 = "178ed29fd5b2a2cfc3bd31c13375ae925623ff36"
uuid = "82ae8749-77ed-4fe6-ae5f-f523153014b0"
version = "1.8.0"

[[deps.StatsBase]]
deps = ["AliasTables", "DataAPI", "DataStructures", "IrrationalConstants", "LinearAlgebra", "LogExpFunctions", "Missings", "Printf", "Random", "SortingAlgorithms", "SparseArrays", "Statistics", "StatsAPI"]
git-tree-sha1 = "e4d7a1a0edc20af42689ea6f4f3587a2175d50ee"
uuid = "2913bbd2-ae8a-5f71-8c99-4fb6c76f3a91"
version = "0.34.12"

[[deps.StatsFuns]]
deps = ["HypergeometricFunctions", "IrrationalConstants", "LogExpFunctions", "Reexport", "Rmath", "SpecialFunctions"]
git-tree-sha1 = "91f091a8716a6bb38417a6e6f274602a19aaa685"
uuid = "4c63d2b9-4356-54db-8cca-17b64c39e42c"
version = "1.5.2"
weakdeps = ["ChainRulesCore", "InverseFunctions"]

    [deps.StatsFuns.extensions]
    StatsFunsChainRulesCoreExt = "ChainRulesCore"
    StatsFunsInverseFunctionsExt = "InverseFunctions"

[[deps.StringManipulation]]
deps = ["PrecompileTools"]
git-tree-sha1 = "d05693d339e37d6ab134c5ab53c29fce5ee5d7d5"
uuid = "892a3eda-7b42-436c-8928-eab12a02cf0e"
version = "0.4.4"

[[deps.StructArrays]]
deps = ["ConstructionBase", "DataAPI", "Tables"]
git-tree-sha1 = "ad8002667372439f2e3611cfd14097e03fa4bccd"
uuid = "09ab397b-f2b6-538f-b94a-2f83cf4a842a"
version = "0.7.3"

    [deps.StructArrays.extensions]
    StructArraysAdaptExt = "Adapt"
    StructArraysGPUArraysCoreExt = ["GPUArraysCore", "KernelAbstractions"]
    StructArraysLinearAlgebraExt = "LinearAlgebra"
    StructArraysSparseArraysExt = "SparseArrays"
    StructArraysStaticArraysExt = "StaticArrays"

    [deps.StructArrays.weakdeps]
    Adapt = "79e6a3ab-5dfb-504d-930d-738a2a938a0e"
    GPUArraysCore = "46192b85-c4d5-4398-a991-12ede77f4527"
    KernelAbstractions = "63c18a36-062a-441e-b654-da1e3ab1ce7c"
    LinearAlgebra = "37e2e46d-f89d-539d-b4ee-838fcccc9c8e"
    SparseArrays = "2f01184e-e22b-5df5-ae63-d93ebab69eaf"
    StaticArrays = "90137ffa-7385-5640-81b9-e52037218182"

[[deps.StructUtils]]
deps = ["Dates", "UUIDs"]
git-tree-sha1 = "82bee338d650aa515f31866c460cb7e3bcef90b8"
uuid = "ec057cc2-7a8d-4b58-b3b3-92acb9f63b42"
version = "2.8.2"

    [deps.StructUtils.extensions]
    StructUtilsMeasurementsExt = ["Measurements"]
    StructUtilsStaticArraysCoreExt = ["StaticArraysCore"]
    StructUtilsTablesExt = ["Tables"]

    [deps.StructUtils.weakdeps]
    Measurements = "eff96d63-e80a-5855-80a2-b1b0885c5ab7"
    StaticArraysCore = "1e83bf80-4336-4d27-bf5d-d5a4f845583c"
    Tables = "bd369af6-aec1-5ad0-b16a-f7cc5008161c"

[[deps.StyledStrings]]
uuid = "f489334b-da3d-4c2e-b8f0-e476e12c162b"
version = "1.11.0"

[[deps.SuiteSparse]]
deps = ["Libdl", "LinearAlgebra", "Serialization", "SparseArrays"]
uuid = "4607b0f0-06f3-5cda-b6b1-a6196a1729e9"

[[deps.SuiteSparse_jll]]
deps = ["Artifacts", "Libdl", "libblastrampoline_jll"]
uuid = "bea87d4a-7f5b-5778-9afe-8cc45184846c"
version = "7.8.3+2"

[[deps.TOML]]
deps = ["Dates"]
uuid = "fa267f1f-6049-4f14-aa54-33bafae1ed76"
version = "1.0.3"

[[deps.TableTraits]]
deps = ["IteratorInterfaceExtensions"]
git-tree-sha1 = "c06b2f539df1c6efa794486abfb6ed2022561a39"
uuid = "3783bdb8-4a98-5b6b-af9a-565f29a5fe9c"
version = "1.0.1"

[[deps.Tables]]
deps = ["DataAPI", "DataValueInterfaces", "IteratorInterfaceExtensions", "OrderedCollections", "TableTraits"]
git-tree-sha1 = "f2c1efbc8f3a609aadf318094f8fc5204bdaf344"
uuid = "bd369af6-aec1-5ad0-b16a-f7cc5008161c"
version = "1.12.1"

[[deps.Tar]]
deps = ["ArgTools", "SHA"]
uuid = "a4e569a6-e804-4fa4-b0f3-eef7a1d5b13e"
version = "1.10.0"

[[deps.TensorCore]]
deps = ["LinearAlgebra"]
git-tree-sha1 = "1feb45f88d133a655e001435632f019a9a1bcdb6"
uuid = "62fd8b95-f654-4bbd-a8a5-9c27f68ccd50"
version = "0.1.1"

[[deps.Test]]
deps = ["InteractiveUtils", "Logging", "Random", "Serialization"]
uuid = "8dfed614-e22c-5e08-85e1-65c5234f0b40"
version = "1.11.0"

[[deps.TiffImages]]
deps = ["CodecZstd", "ColorTypes", "DataStructures", "DocStringExtensions", "FileIO", "FixedPointNumbers", "IndirectArrays", "Inflate", "Mmap", "OffsetArrays", "PkgVersion", "PrecompileTools", "ProgressMeter", "SIMD", "UUIDs"]
git-tree-sha1 = "9ca5f1f2d42f80df4b8c9f6ab5a64f438bbd9976"
uuid = "731e570b-9d59-4bfa-96dc-6df516fadf69"
version = "0.11.9"

[[deps.TranscodingStreams]]
git-tree-sha1 = "0c45878dcfdcfa8480052b6ab162cdd138781742"
uuid = "3bb67fe8-82b1-5028-8e26-92a6c54297fa"
version = "0.11.3"

[[deps.Tricks]]
git-tree-sha1 = "311349fd1c93a31f783f977a71e8b062a57d4101"
uuid = "410a4b4d-49e4-4fbc-ab6d-cb71b17b3775"
version = "0.1.13"

[[deps.TriplotBase]]
git-tree-sha1 = "4d4ed7f294cda19382ff7de4c137d24d16adc89b"
uuid = "981d1d27-644d-49a2-9326-4793e63143c3"
version = "0.1.0"

[[deps.URIs]]
git-tree-sha1 = "bef26fb046d031353ef97a82e3fdb6afe7f21b1a"
uuid = "5c2747f8-b7ea-4ff2-ba2e-563bfd36b1d4"
version = "1.6.1"

[[deps.UUIDs]]
deps = ["Random", "SHA"]
uuid = "cf7118a7-6976-5b1a-9a39-7adc72f591a4"
version = "1.11.0"

[[deps.Unicode]]
uuid = "4ec0a83e-493e-50e2-b9ac-8f72acf5a8f5"
version = "1.11.0"

[[deps.UnicodeFun]]
deps = ["REPL"]
git-tree-sha1 = "53915e50200959667e78a92a418594b428dffddf"
uuid = "1cfade01-22cf-5700-b092-accc4b62d6e1"
version = "0.4.1"

[[deps.Unitful]]
deps = ["Dates", "LinearAlgebra", "Random"]
git-tree-sha1 = "57e1b2c9de4bd6f40ecb9de4ac1797b81970d008"
uuid = "1986cc42-f94f-5a68-af5c-568840ba703d"
version = "1.28.0"

    [deps.Unitful.extensions]
    ConstructionBaseUnitfulExt = "ConstructionBase"
    ForwardDiffExt = "ForwardDiff"
    InverseFunctionsUnitfulExt = "InverseFunctions"
    LatexifyExt = ["Latexify", "LaTeXStrings"]
    NaNMathExt = "NaNMath"
    PrintfExt = "Printf"

    [deps.Unitful.weakdeps]
    ConstructionBase = "187b0558-2788-49d3-abe0-74a17ed4e7c9"
    ForwardDiff = "f6369f11-7733-5829-9624-2563aa707210"
    InverseFunctions = "3587e190-3f89-42d0-90ee-14403ec27112"
    LaTeXStrings = "b964fa9f-0449-5b57-a5c2-d3ea65f4040f"
    Latexify = "23fbe1c1-3f47-55db-b15f-69d7ec21a316"
    NaNMath = "77ba4419-2d1f-58cd-9bb1-8ffee604a2e3"
    Printf = "de0858da-6303-5e67-8744-51eddeeeb8d7"

[[deps.WeakRefStrings]]
deps = ["DataAPI", "InlineStrings", "Parsers"]
git-tree-sha1 = "0716e01c3b40413de5dedbc9c5c69f27cddfddfc"
uuid = "ea10d353-3f73-51f8-a26c-33c1cb351aa5"
version = "1.4.3"

[[deps.WebP]]
deps = ["CEnum", "ColorTypes", "FileIO", "FixedPointNumbers", "ImageCore", "libwebp_jll"]
git-tree-sha1 = "aa1ca3c47f119fbdae8770c29820e5e6119b83f2"
uuid = "e3aaa7dc-3e4b-44e0-be63-ffb868ccd7c1"
version = "0.1.3"

[[deps.WoodburyMatrices]]
deps = ["LinearAlgebra", "SparseArrays"]
git-tree-sha1 = "248a7031b3da79a127f14e5dc5f417e26f9f6db7"
uuid = "efce3f68-66dc-5838-9240-27a6d6f5f9b6"
version = "1.1.0"

[[deps.WorkerUtilities]]
git-tree-sha1 = "cd1659ba0d57b71a464a29e64dbc67cfe83d54e7"
uuid = "76eceee3-57b5-4d4a-8e66-0e911cebbf60"
version = "1.6.1"

[[deps.XZ_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl"]
git-tree-sha1 = "b29c22e245d092b8b4e8d3c09ad7baa586d9f573"
uuid = "ffd25f8a-64ca-5728-b0f7-c24cf3aae800"
version = "5.8.3+0"

[[deps.Xorg_libX11_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl", "Xorg_libxcb_jll", "Xorg_xtrans_jll"]
git-tree-sha1 = "808090ede1d41644447dd5cbafced4731c56bd2f"
uuid = "4f6342f7-b3d2-589e-9d20-edeb45f2b2bc"
version = "1.8.13+0"

[[deps.Xorg_libXau_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl"]
git-tree-sha1 = "aa1261ebbac3ccc8d16558ae6799524c450ed16b"
uuid = "0c0b7dd1-d40b-584c-a123-a41640f87eec"
version = "1.0.13+0"

[[deps.Xorg_libXdmcp_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl"]
git-tree-sha1 = "52858d64353db33a56e13c341d7bf44cd0d7b309"
uuid = "a3789734-cfe1-5b06-b2d0-1dd0d9d62d05"
version = "1.1.6+0"

[[deps.Xorg_libXext_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl", "Xorg_libX11_jll"]
git-tree-sha1 = "1a4a26870bf1e5d26cd585e38038d399d7e65706"
uuid = "1082639a-0dae-5f34-9b06-72781eeb8cb3"
version = "1.3.8+0"

[[deps.Xorg_libXfixes_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl", "Xorg_libX11_jll"]
git-tree-sha1 = "75e00946e43621e09d431d9b95818ee751e6b2ef"
uuid = "d091e8ba-531a-589c-9de9-94069b037ed8"
version = "6.0.2+0"

[[deps.Xorg_libXrender_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl", "Xorg_libX11_jll"]
git-tree-sha1 = "7ed9347888fac59a618302ee38216dd0379c480d"
uuid = "ea2f1a96-1ddc-540d-b46f-429655e07cfa"
version = "0.9.12+0"

[[deps.Xorg_libpciaccess_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl", "Zlib_jll"]
git-tree-sha1 = "58972370b81423fc546c56a60ed1a009450177c3"
uuid = "a65dc6b1-eb27-53a1-bb3e-dea574b5389e"
version = "0.19.0+0"

[[deps.Xorg_libxcb_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl", "Xorg_libXau_jll", "Xorg_libXdmcp_jll"]
git-tree-sha1 = "bfcaf7ec088eaba362093393fe11aa141fa15422"
uuid = "c7cfdc94-dc32-55de-ac96-5a1b8d977c5b"
version = "1.17.1+0"

[[deps.Xorg_xtrans_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl"]
git-tree-sha1 = "a63799ff68005991f9d9491b6e95bd3478d783cb"
uuid = "c5fb5394-a638-5e4d-96e5-b29de1b5cf10"
version = "1.6.0+0"

[[deps.Zlib_jll]]
deps = ["Libdl"]
uuid = "83775a58-1f1d-513f-b197-d71354ab007a"
version = "1.3.1+2"

[[deps.Zstd_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl"]
git-tree-sha1 = "446b23e73536f84e8037f5dce465e92275f6a308"
uuid = "3161d3a3-bdf6-5164-811a-617609db77b4"
version = "1.5.7+1"

[[deps.isoband_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl", "Pkg"]
git-tree-sha1 = "51b5eeb3f98367157a7a12a1fb0aa5328946c03c"
uuid = "9a68df92-36a6-505f-a73e-abb412b6bfb4"
version = "0.2.3+0"

[[deps.libaom_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl"]
git-tree-sha1 = "850b06095ee71f0135d644ffd8a52850699581ed"
uuid = "a4ae2306-e953-59d6-aa16-d00cac43593b"
version = "3.13.3+0"

[[deps.libass_jll]]
deps = ["Artifacts", "Bzip2_jll", "FreeType2_jll", "FriBidi_jll", "HarfBuzz_jll", "JLLWrappers", "Libdl", "Zlib_jll"]
git-tree-sha1 = "125eedcb0a4a0bba65b657251ce1d27c8714e9d6"
uuid = "0ac62f75-1d6f-5e53-bd7c-93b484bb37c0"
version = "0.17.4+0"

[[deps.libblastrampoline_jll]]
deps = ["Artifacts", "Libdl"]
uuid = "8e850b90-86db-534c-a0d3-1478176c7d93"
version = "5.15.0+0"

[[deps.libdrm_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl", "Xorg_libpciaccess_jll"]
git-tree-sha1 = "63aac0bcb0b582e11bad965cef4a689905456c03"
uuid = "8e53e030-5e6c-5a89-a30b-be5b7263a166"
version = "2.4.125+1"

[[deps.libfdk_aac_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl"]
git-tree-sha1 = "646634dd19587a56ee2f1199563ec056c5f228df"
uuid = "f638f0a6-7fb0-5443-88ba-1cc74229b280"
version = "2.0.4+0"

[[deps.libpng_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl", "Zlib_jll"]
git-tree-sha1 = "e51150d5ab85cee6fc36726850f0e627ad2e4aba"
uuid = "b53b4c65-9356-5827-b1ea-8c7a1a84506f"
version = "1.6.58+0"

[[deps.libsixel_jll]]
deps = ["Artifacts", "JLLWrappers", "JpegTurbo_jll", "Libdl", "libpng_jll"]
git-tree-sha1 = "c1733e347283df07689d71d61e14be986e49e47a"
uuid = "075b6546-f08a-558a-be8f-8157d0f608a5"
version = "1.10.5+0"

[[deps.libva_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl", "Xorg_libX11_jll", "Xorg_libXext_jll", "Xorg_libXfixes_jll", "libdrm_jll"]
git-tree-sha1 = "7dbf96baae3310fe2fa0df0ccbb3c6288d5816c9"
uuid = "9a156e7d-b971-5f62-b2c9-67348b8fb97c"
version = "2.23.0+0"

[[deps.libvorbis_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl", "Ogg_jll"]
git-tree-sha1 = "11e1772e7f3cc987e9d3de991dd4f6b2602663a5"
uuid = "f27f6e37-5d2b-51aa-960f-b287f2bc3b7a"
version = "1.3.8+0"

[[deps.libwebp_jll]]
deps = ["Artifacts", "Giflib_jll", "JLLWrappers", "JpegTurbo_jll", "Libdl", "Libglvnd_jll", "Libtiff_jll", "libpng_jll"]
git-tree-sha1 = "4e4282c4d846e11dce56d74fa8040130b7a95cb3"
uuid = "c5f90fcd-3b7e-5836-afba-fc50a0988cb2"
version = "1.6.0+0"

[[deps.nghttp2_jll]]
deps = ["Artifacts", "Libdl"]
uuid = "8e850ede-7688-5339-a07c-302acd2aaf8d"
version = "1.64.0+1"

[[deps.p7zip_jll]]
deps = ["Artifacts", "CompilerSupportLibraries_jll", "Libdl"]
uuid = "3f19e933-33d8-53b3-aaab-bd5110c3b7a0"
version = "17.7.0+0"

[[deps.x264_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl"]
git-tree-sha1 = "14cc7083fc6dff3cc44f2bc435ee96d06ed79aa7"
uuid = "1270edf5-f2f9-52d2-97e9-ab00b5d0237a"
version = "10164.0.1+0"

[[deps.x265_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl"]
git-tree-sha1 = "e7b67590c14d487e734dcb925924c5dc43ec85f3"
uuid = "dfaa095f-4041-5dcd-9319-2fabd8486b76"
version = "4.1.0+0"
"""

# ╔═╡ Cell order:
# ╠═8a2ba922-6b3e-11f1-b99c-2db0261191ea
# ╠═38d83e6f-28ba-4f88-b7fa-9714635e0e89
# ╟─eda2bbb6-bd94-4df1-9fc5-bacb40aecef8
# ╠═e11e6a16-95d3-4bc1-abaa-9e4eff7170c4
# ╟─8261aee3-5488-4643-b0d8-2685a58ba466
# ╟─51003ac4-92f2-4569-a359-6ebc2917cfde
# ╟─779f60bf-2c8b-431a-a5d4-5b4f6d92c3ec
# ╠═a2dff2c7-2d4e-4b7c-8308-61c2f40ebd9b
# ╠═cbe68b70-a19a-470e-8115-c4fd02cbdce8
# ╟─99808240-5331-42b8-a514-40f9908344c6
# ╟─8b4e2c53-ca61-43c3-b896-1cfe6f4b64e4
# ╟─38be924a-dd22-458b-bb44-53941ab8012d
# ╟─fbe81a47-b4a6-4300-b2ba-c11b31a16d2c
# ╠═3ae25c95-e189-403e-8ebf-0c5bc5dd1cff
# ╠═61ef5ff5-d78e-46e5-811e-c7452928d90a
# ╠═9a698e64-a8af-4d03-895c-5ac75ebd8af0
# ╠═873ffbb0-ebe7-44b1-a45f-4ed11c935f41
# ╠═2b8b6d29-7d5c-488e-975d-d36001e2717c
# ╠═63c3629d-7d64-43ae-99c8-85e7eacb70d2
# ╠═d95bc6cb-a555-4572-9f10-8c67172c8b49
# ╠═dc6bdc8a-4414-485c-b3ca-9291c26381a3
# ╠═d492fef5-406f-41b0-8f7f-4893a81fdb32
# ╠═605319b6-8246-4ff2-9d11-7067dec39438
# ╠═34d4b78d-6ab3-4f52-b45e-89f9e8d9928e
# ╠═82bbab99-3fc2-4413-9c6f-41cc0daa0fc8
# ╠═be3121d4-f4f9-4fbd-9929-85d4c6e0f802
# ╠═09378bc1-2f2c-4b1c-bd84-c4de3a3e583a
# ╠═6c07661f-6879-4f29-a581-3f010af92a8d
# ╠═1eeb4bc8-063b-475d-8584-91a86886b9da
# ╠═86f0e5fd-d5d4-426f-9693-b738458728da
# ╠═58a9d943-81bf-4a3c-b62c-93f0522174d2
# ╠═2ccff24e-c904-474e-bc95-3bbf13a5bd4f
# ╠═c84e0b6b-c20e-46d0-9f31-53e9f15ad9e4
# ╠═14d69bec-6dc0-454e-8909-d7d858e3d92b
# ╠═41c3c9be-bc69-44b4-930d-c7e3fe1bea8e
# ╠═efcab66c-22f1-460f-9919-e8339867f06b
# ╠═429ae21c-d85e-4c7a-a3d5-90aebc89865c
# ╠═7098c7b1-6b88-42a1-8415-4ab51a771250
# ╠═557f235d-b38e-42f0-8a0b-edb579107c2c
# ╠═219a81d7-e658-43c2-a556-ac63651bf593
# ╠═356fcb47-1da3-4de9-aed3-fecefb284683
# ╠═6bdf23e4-35d6-4023-bdb8-c013f86286f1
# ╠═a956d5f8-d1af-4ce5-992a-a81dc2f89b19
# ╠═c2dd5768-c186-4076-9249-38e5b90b755f
# ╠═4ba0fc8f-efae-4be2-8fca-29cda4a780af
# ╠═e5e544c3-e775-4ea5-9055-691789c805e0
# ╠═ef0d6913-ab8a-4d80-81ac-1f8bc396752c
# ╠═ee588f57-81d2-4b14-9377-c10017fdb351
# ╠═790f75f8-3213-4137-a200-4ac1e6f304f2
# ╠═b746eff1-326c-4c13-8a04-d707a9ba1fd3
# ╠═d1cf33c0-bff1-4a97-b178-61316b852526
# ╠═a7bd5d99-f3b4-468e-9a98-4d948b1fe161
# ╠═973e511f-7b66-4d7c-ab08-d9fbad460a13
# ╠═52ace902-3fbb-4494-9400-5861dcebd233
# ╠═743bc4e4-f71d-48ac-ac24-2cb48b23f82f
# ╠═28e67e7f-b4e0-4223-accc-e4f5a1413341
# ╠═a3b8acea-a326-48f2-9b6e-7df4c3541432
# ╠═5ce30eb7-49a2-447e-a3cb-cdf0bc1dce01
# ╠═69cc8347-f7e1-47f9-b039-d19c2880dcd2
# ╠═7a80e57b-b197-4e5b-adc9-bc1dd4a0c075
# ╠═77604821-46fb-4d33-8b94-c542dfe3084c
# ╠═491bd32d-136b-42e7-80e6-d3cd2f7796b9
# ╠═4b79307b-7fd1-45d8-a58b-8d07a1fb7aff
# ╠═33c485b4-19dc-46a8-9314-a9fe8befd541
# ╠═d98ee6e2-5725-4288-ac82-10e5e1bb9975
# ╠═129753f9-9c62-4583-87a8-d8920e8f3016
# ╠═b065e3b2-c56a-4841-b6cd-0957cf0c62e8
# ╠═49aea5e9-c149-4eef-b5f2-593204a62508
# ╠═655e7a6f-950b-4884-8fe4-113969fab9a7
# ╠═5389d91f-630c-464e-8c75-b923710e5689
# ╠═9e8515c8-fffd-4e4c-a95f-d77316819f43
# ╠═91650efe-e3cd-48a8-abd0-80dc1b4aadc9
# ╠═6c483179-a62c-468a-bcef-02ba1cee6f51
# ╠═16c6b7ee-5fe6-43aa-a071-97fbee24fa57
# ╠═7c3ea6a8-5063-4920-87a2-ac6564c454a7
# ╠═759b4cdf-4eca-4da7-860d-d894977c8a03
# ╠═e55f6fad-2794-41d7-a232-32175a8586b4
# ╠═61d4b880-5203-409f-8367-f2a904defa1d
# ╠═759f8031-d953-499d-9168-afc426685089
# ╠═5642a31a-a00f-47ba-b6e2-cd0dc7f332aa
# ╠═f83e2b03-fbbf-4dda-acff-a793fff2f9fc
# ╠═8da5b207-c6e0-43f9-b0b1-abbddbeb353f
# ╠═abb16a17-ef06-479a-9ae1-580a0a6bc4bd
# ╠═13268ec3-a1de-409a-b0bb-85ed867fe331
# ╠═470b4b06-61c2-46dc-ab36-6707524977f5
# ╟─00000000-0000-0000-0000-000000000001
# ╟─00000000-0000-0000-0000-000000000002
