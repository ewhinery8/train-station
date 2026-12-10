//! Edit helpers shared by the checkpoint tests: rewrite a saved archive with edited tensors and
//! manifest fields, and the `Edit` closure type the alteration tables use.
#![allow(dead_code)]

use std::path::Path;

use train_station::io::{
    ApplicationFields, Archive, ArchiveOptions, ArchiveProfile, Limits, LoadContext, save_archive,
};
use train_station::{Tensor, default_runtime};

/// A copy of `source` with its tensors and manifest edited by `edit`.
pub fn rewrite(
    source: &Path,
    destination: &Path,
    edit: impl FnOnce(&mut Vec<(String, Tensor)>, &mut Vec<(String, String)>),
) {
    let mut archive = Archive::open_file(source, Limits::default()).unwrap();
    let mut fields: Vec<(String, String)> = archive
        .metadata()
        .application()
        .iter()
        .map(|(key, value)| (key.to_owned(), value.to_owned()))
        .collect();

    let runtime = default_runtime().unwrap();
    let mut entries = archive.load_all(&LoadContext::new(&runtime)).unwrap();
    edit(&mut entries, &mut fields);

    let mut application = ApplicationFields::new();
    for (key, value) in &fields {
        application.insert(key.as_str(), value.as_str()).unwrap();
    }

    let borrowed: Vec<(&str, &Tensor)> = entries
        .iter()
        .map(|(name, tensor)| (name.as_str(), tensor))
        .collect();

    let options = ArchiveOptions::default()
        .with_profile(ArchiveProfile::TrainStationV1)
        .with_digests(true)
        .with_application(application);
    save_archive(destination, &borrowed, &options).unwrap();
}

pub fn set(fields: &mut [(String, String)], key: &str, value: &str) {
    fields.iter_mut().find(|(name, _)| name == key).unwrap().1 = value.to_owned();
}

pub fn entry<'a>(entries: &'a mut [(String, Tensor)], name: &str) -> &'a mut (String, Tensor) {
    entries.iter_mut().find(|(entry, _)| entry == name).unwrap()
}

pub type Edit = Box<dyn FnOnce(&mut Vec<(String, Tensor)>, &mut Vec<(String, String)>)>;
