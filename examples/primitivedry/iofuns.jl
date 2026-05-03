
function load_ds_variables(var_names::Vector{String}, ds_filename::String)
    var_values = NC.NCDataset(ds_filename, "r") do ds
        vs = Dict{String,Array}()
        for var_name = var_names
            vs[var_name] = Array(ds[var_name])
        end
        vs
    end
    return var_values
end

