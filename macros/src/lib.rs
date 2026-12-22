use proc_macro::TokenStream;
use quote::quote;
use syn::{parse_macro_input, Data, DeriveInput, Fields};

#[proc_macro_derive(Module)]
pub fn derive_module(input: TokenStream) -> TokenStream {
    let input = parse_macro_input!(input as DeriveInput);
    let name = &input.ident;

    let fields = match &input.data {
        Data::Struct(data) => match &data.fields {
            Fields::Named(fields) => &fields.named,
            _ => panic!("Module can only be derived for structs with named fields"),
        },
        _ => panic!("Module can only be derived for structs"),
    };

    let recurse = fields.iter().map(|f| {
        let name = &f.ident;
        quote! {
            params.extend(::nexus_ml::nn::Module::parameters(&self.#name));
        }
    });

    let mut generics = input.generics.clone();
    for field in fields {
        let ty = &field.ty;
        generics
            .make_where_clause()
            .predicates
            .push(syn::parse_quote!(#ty: ::nexus_ml::nn::Module));
    }
    let (impl_generics, ty_generics, where_clause) = generics.split_for_impl();

    let expanded = quote! {
        impl #impl_generics ::nexus_ml::nn::Module for #name #ty_generics #where_clause {
            fn parameters(&self) -> Vec<::nexus_ml::Tensor> {
                let mut params = Vec::new();
                #(#recurse)*
                params
            }
        }
    };

    TokenStream::from(expanded)
}
