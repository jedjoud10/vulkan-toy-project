#[cfg(feature="dynamically-loaded-assets")]
mod dynamically_loaded {
    use std::{borrow::Cow, io::Read, path::{PathBuf, Path}};
    use super::*;

    pub fn load_from_root<T: AsRef<Path>>(value: &T) -> Option<Cow<'static, [u8]>> {
        log::debug!("load '{:?}' dynamically", value.as_ref());
        let manifest_dir = env!("CARGO_MANIFEST_DIR");
        let mut path = PathBuf::from(manifest_dir);
        path.push("assets");
        path.push(value);
        
        let mut file = std::fs::File::open(path).ok()?;
        
        let mut vec = Vec::<u8>::new();
        file.read_to_end(&mut vec).ok()?;
        Some(Cow::Owned(vec))
    }  
}

#[cfg(not(feature="dynamically-loaded-assets"))]
mod statically_loaded {
    use std::{borrow::Cow, path::{Path, PathBuf}, str::FromStr};

    static ASSETS: include_dir::Dir = include_dir::include_dir!("$CARGO_MANIFEST_DIR/assets");

    pub fn load_from_root<T: AsRef<Path>>(value: &T) -> Option<Cow<'static, [u8]>> {
        log::debug!("load '{:?}' statically", value.as_ref());
        ASSETS.get_entry(value).map(|dir_entry| dir_entry.as_file()).flatten().map(|x| Cow::Borrowed(x.contents()))
    }
}

#[cfg(feature="dynamically-loaded-assets")]
pub use dynamically_loaded::*;


#[cfg(not(feature="dynamically-loaded-assets"))]
pub use statically_loaded::*;


use std::{borrow::Cow, path::PathBuf, str::FromStr};
pub fn load_from_folder(folder: &str, value: &str) -> Option<Cow<'static, [u8]>> {
    let mut path = PathBuf::from_str(folder).unwrap();
    path.push(value);
    load_from_root(&path)
}

pub fn load_compiled_shader(value: &str) -> Option<Cow<'static, [u8]>> {
    load_from_folder("compiled_shaders", value)
}

pub fn load_material_texture(value: &str) -> Option<Cow<'static, [u8]>> {
    load_from_folder("materials", value)
}

pub fn load_model(value: &str) -> Option<Cow<'static, [u8]>> {
    load_from_folder("models", value)
}