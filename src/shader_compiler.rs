use std::collections::HashMap;




pub struct ShaderCompilationResult {
    pub compiled: HashMap<String, Vec<u8>>,
    pub time_taken: f32,
    pub num_shaders_compiled: usize,
    pub num_shaders_skipped: usize,
    pub num_shaders_errors: usize,
}

#[cfg(not(feature = "shader-hot-reload"))]
pub mod compiler {
    use rayon::iter::{IntoParallelIterator, Once, ParallelIterator};
    use super::*;

    // TODO: implement some sort of caching system that avoid recompiling shaders that have already been compiled
    // compiles shaders that are actually used by pipelines. does NOT compile unused shaders
    pub fn compile_required_shaders(force_clean: bool, pipelines: &[crate::pipeline::PipelineCreateSettings]) -> Result<ShaderCompilationResult, ShaderCompilationResult> {
        let compiled = HashMap::from_iter(
            pipelines.iter().map(|pipeline| {
                // TODO: handle errors more elegantly
                // TODO: disable shader hot-reloading capability when we do not support the feature (avoids spooling up the extra shader compilation thread)
                let name_with_extension = format!("{}.spv", pipeline.file_name_without_extension);
                let data = crate::assets::load_compiled_shader(&name_with_extension).unwrap().to_vec();

                (pipeline.file_name_without_extension.to_string(), data)
            })
        );

        Ok(ShaderCompilationResult {
            compiled,
            time_taken: 0f32,
            num_shaders_compiled: 0,
            num_shaders_errors: 0,
            num_shaders_skipped: 0,
        })
    }
}


#[cfg(feature = "shader-hot-reload")]
pub mod compiler {
    use rayon::iter::{IntoParallelIterator, Once, ParallelIterator};
    use std::{
        borrow::Cow, cell::{Cell, LazyCell, OnceCell, RefCell}, collections::HashMap, env, ffi::CString, fs::{self, DirEntry, File}, io::Write, path::{Path, PathBuf}, sync::{LazyLock, Mutex}, time::SystemTime
    };

    use super::*;
    use shader_slang::{CompileTarget, CompilerOptions, ComponentType, DebugInfoLevel, GlobalSession, Module, OptimizationLevel, Session, SessionDesc, TargetDesc};
    type CompilationError = (String, shader_slang::Error);
    type CompiledEntry = Result<Option<(String, Vec<u8>)>, CompilationError>;

    thread_local! {
        static THREAD_LOCAL_GLOBAL_SESSION: OnceCell<GlobalSession> = OnceCell::new();
    }

    #[derive(Default)]
    struct CachedModuleDeps {
        paths_and_last_write_time: HashMap<String, SystemTime>
    }

    #[derive(Default)]
    struct ShaderCache {
        file_name_to_dependency_file_paths: HashMap<String, CachedModuleDeps>,
    }

    static SHADER_COMPILATION_CACHE: LazyLock<Mutex<ShaderCache>> = LazyLock::new(|| Mutex::new(ShaderCache::default()));

    // returns None if the module's dependent files have not changed since last compilation
    fn load_module(session: &Session, file_name: &str) -> CompiledEntry {
        fn inner(session: &Session, file_name: &str) -> shader_slang::Result<Option<(String, Vec<u8>)>> {
            let file_name_with_extension = &format!("{file_name}.slang");

            log::debug!("loading module for file '{}'", file_name_with_extension);
            let module: Module = session.load_module(file_name_with_extension)?;

            // ERROR: for some reason `target_code` does not return Err, even when there is no valid target code
            // it just gives an undefined blob. program crashes when you try to `as_slice` it.
            // this is why we have this earlier check
            // TODO: report as issue?
            if module.entry_point_count() == 0 {
                log::trace!("{file_name}: module does not have entry points, exiting early");
                return Ok(None);
            }


            let mut component_types = Vec::<ComponentType>::new();
            component_types.push(ComponentType::from(module.clone()));
            for entry_point in module.entry_points() {
                log::trace!("{file_name}: adding entry point {:?}", entry_point.function_reflection().name());
                component_types.push(ComponentType::from(entry_point));
            }

            log::debug!("linking modules for file '{}'", file_name_with_extension);
            let program = session.create_composite_component_type(&component_types)?;
            let linked_program = program.link()?;
            let shader_bytecode = linked_program.target_code(0)?;
            let raw = shader_bytecode.as_slice();

            let mut shader_cache = SHADER_COMPILATION_CACHE.lock().unwrap();
            let entry = shader_cache.file_name_to_dependency_file_paths.entry(file_name.to_owned()).or_default();
            for dep_path in module.dependency_file_paths() {
                let path = Path::new(dep_path);
                let file = std::fs::metadata(path).unwrap();
                let write_time = file.modified().unwrap();
                entry.paths_and_last_write_time.insert(dep_path.to_string(), write_time);
            }

            return Ok(Some((file_name.to_string(), raw.to_vec())));
        }

        inner(session, file_name).map_err(|slang_error| (file_name.to_string(), slang_error))

        /*
        // write the file to the compiled shaders folder
        let mut path = PathBuf::from(compiled_shader_folder_path);
        path.push(format!("{file_name}.spv"));
        let mut file = File::create(&path).unwrap();
        file.write_all(shader_bytecode.as_slice()).unwrap();
        */
    }

    // https://doc.rust-lang.org/nightly/std/fs/fn.read_dir.html#examples
    fn visit_dirs(dir: &Path, list: &mut Vec<DirEntry>) {
        if dir.is_dir() {
            for entry in fs::read_dir(dir).unwrap() {
                let entry = entry.unwrap();
                if entry.path().is_dir() {
                    visit_dirs(&entry.path(), list);
                } else {
                    list.push(entry);
                }
            }
        }
    }

    // TODO: implement some sort of caching system that avoid recompiling shaders that have already been compiled
    // compiles shaders that are actually used by pipelines. does NOT compile unused shaders
    pub fn compile_required_shaders(force_clean: bool, pipelines: &[crate::pipeline::PipelineCreateSettings]) -> Result<ShaderCompilationResult, ShaderCompilationResult> {
        log::info!("compiling slang shaders");
        let start = std::time::Instant::now();

        // must use the absolute path for the search paths to pass to Slang, cannot use relative paths otherwise shader compilation fails when running the executable by itself
        let manifest_dir = env!("CARGO_MANIFEST_DIR");

        // visit all the files inside the shaders/other folders
        let manifest_dir_path = PathBuf::from(manifest_dir);

        let mut assets_dir = manifest_dir_path.clone();
        assets_dir.push("assets");

        let mut shaders_path = assets_dir.clone();
        shaders_path.push("shaders");

        log::info!("visiting shader directories");
        let mut entries = Vec::<DirEntry>::new();

        // HACK: no need to compile modules for utility files
        //visit_dirs(&shaders_path, &mut entries);
        for entry in fs::read_dir(shaders_path).unwrap() {
            let entry = entry.unwrap();
            if entry.path().is_file() && pipelines.iter().any(|x| x.file_name_without_extension == entry.path().file_prefix().unwrap().to_str().unwrap()) {
                entries.push(entry);
            }
        }

        // if we are forcing a clean recompilation, we cannot skip compiling unmodified shaders
        let pre_retain_count = entries.len();
        let num_total = pre_retain_count;
        let mut post_retain_count = num_total;

        if !force_clean {
            // get rid of entries that will be skipped because of unchanged dependencies
            let shader_cache = SHADER_COMPILATION_CACHE.lock().unwrap();
            entries.retain(|entry| {
                let mut should_compile = false;
                let file_name = entry.file_name().into_string().unwrap();
                let file_name = file_name.split(".").next().unwrap();

                // if the entry is not in the cache, it must be compiled
                if let Some(deps) = shader_cache.file_name_to_dependency_file_paths.get(file_name) {
                    // check if ALL dependency files have NOT BEEN changed since last time
                    for (dep_path, last_write_time) in deps.paths_and_last_write_time.iter() {
                        let dep_path = Path::new(dep_path);
                        let file = std::fs::metadata(dep_path).unwrap();
                        let write_time = file.modified().unwrap();
                        should_compile |= write_time > *last_write_time;
                    }

                    should_compile
                } else {
                    true
                }
            });
            drop(shader_cache);
            let post_retain_count = entries.len();
        }
        
        let num_skipped = pre_retain_count-post_retain_count;

        // running this on multiple threads does help, but we incur the cost of creating a GlobalSession for EACH thread
        // plus, shared files that are imported will be re-compiled. uggggghhh this sucks
        let compiled_entries: Vec<CompiledEntry> = entries.into_par_iter().map(|entry| {
            THREAD_LOCAL_GLOBAL_SESSION.with(|value| {
                let global_session = value.get_or_init(|| GlobalSession::new().unwrap());

                // TODO: revert optimization level when vulkan-sdk ships with latest slang compiler bugfix for NonUniform indexing
                // nvm I still get the HWRT blocky group artifacts on my hw. AMD driver issue perhaps? could also be a code issue. I might be missing a NonUniform somewhere
                let session_options = CompilerOptions::default()
                    .optimization(OptimizationLevel::None)
                    .debug_information(DebugInfoLevel::Minimal)
                    .obfuscate(false)
                    .no_mangle(true)
                    .disable_specialization(false)
                    .vulkan_use_entry_point_name(true)
                    .matrix_layout_row(true);


                let target_desc = TargetDesc::default().format(CompileTarget::Spirv);
                let targets = [target_desc];

                // TODO: replace with non-hard-coded version
                let tmp_search_paths = ["assets/shaders", "assets/shaders/utils", "assets/shaders/utils/noises"];
                let search_paths_cstrings = tmp_search_paths.into_iter().map(|suffix| {
                    let mut path = PathBuf::new();
                    path.push(manifest_dir);
                    path.push(suffix);

                    let string = path.to_string_lossy();
                    CString::new(string.into_owned()).unwrap()
                }).collect::<Vec<_>>();

                let search_paths_ptrs = search_paths_cstrings.iter().map(|x| {
                    x.as_ptr() as *const i8
                }).collect::<Vec<_>>();

                let session_desc = SessionDesc::default()
                    .targets(&targets)
                    .search_paths(&search_paths_ptrs)
                    .options(&session_options);

                let session = global_session.create_session(&session_desc).unwrap();
                let file_name = entry.file_name().into_string().unwrap();
                let file_name = file_name.split(".").next().unwrap();

                load_module(&session, file_name)
            })
        }).collect::<Vec<CompiledEntry>>();

        let mut compiled = HashMap::<String, Vec<u8>>::new();
        
        let mut num_errored = 0;
        for result in compiled_entries {

            match result {
                Ok(Some((file_name, bytecode))) => {
                    compiled.insert(file_name, bytecode);
                },
                Err((file_name, err)) => {
                    log::error!("shader compilation error for module '{file_name}'");
                    log::error!("{}", err);

                    num_errored += 1;
                },
                _ => {}
            }

        }


        let end = std::time::Instant::now();
        let time_taken = (end-start).as_secs_f32();

        log::info!("compiled {} shaders in {:.2}s", compiled.len(), time_taken);

        if num_errored > 0 {
            Err(ShaderCompilationResult {
                compiled,
                time_taken,
                num_shaders_compiled: num_total-num_skipped,
                num_shaders_skipped: num_skipped,
                num_shaders_errors: num_errored,
            })
        } else {
            Ok(ShaderCompilationResult {
                compiled,
                time_taken,
                num_shaders_compiled: num_total-num_skipped,
                num_shaders_skipped: num_skipped,
                num_shaders_errors: 0,
            })
        }

    }
}
